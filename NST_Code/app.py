import gc
import json
import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, session, jsonify
from flask_wtf import FlaskForm
from flask_bootstrap import Bootstrap
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField
from wtforms.validators import InputRequired
from PIL import Image
import io


app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'supersecretkey')
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
Bootstrap(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(BASE_DIR, 'users.json')


def _load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    try:
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _save_users(users):
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, indent=2)

class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    submit = SubmitField('Transfer Style')

_encoder = None
_decoder = None
_device = None


def get_models():
    """Lazy-import PyTorch and load models to keep web startup under ~50MB RAM."""
    global _encoder, _decoder, _device
    import torch
    from utils.models import VGGEncoder, Decoder

    if _device is None:
        torch.set_num_threads(1)
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _encoder is None or _decoder is None:
        _encoder = VGGEncoder(os.path.join(BASE_DIR, 'vgg_normalised.pth')).to(_device)
        _decoder = Decoder().to(_device)
        _decoder.load_state_dict(
            torch.load(
                os.path.join(BASE_DIR, 'experiment', 'final_exp', 'decoder_final.pth'),
                map_location=_device,
            )
        )
        _encoder.eval()
        _decoder.eval()
        gc.collect()
    return _encoder, _decoder, _device

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    import torch
    from torchvision import transforms
    from utils.utils import adaptive_instance_normalization

    content_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor()
    ])
    content_image = content_transform(content_image).unsqueeze(0).to(device)
    style_image = style_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

    return stylized_image


def save_image(image, path):
    from torchvision import transforms
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)



@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        if not session.get('user'):
            error = 'Please sign in before transferring style.'
            return render_template(
                'index.html',
                form=form,
                result_image=result_image,
                content_image=content_filename,
                style_image=style_filename,
                error=error,
                current_user=session.get('user'),
            )

        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):
                content_filename = secure_filename(form.content.data.filename)
                form.content.data.save(os.path.join(app.config['UPLOAD_FOLDER'], content_filename))
                form.content_path.data = content_filename
        else:
            content_filename = form.content_path.data

        if form.style.data and form.style.data.filename:
            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)
                form.style.data.save(os.path.join(app.config['UPLOAD_FOLDER'], style_filename))
                form.style_path.data = style_filename
        else:
            style_filename = form.style_path.data

        if content_filename and style_filename:
            content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
            style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
            
            try:
                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')

                alpha = float(form.alpha.data)
                encoder, decoder, device = get_models()
                stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha, device)

                result_filename = 'stylized_' + content_filename
                result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
                save_image(stylized_image, result_path)
                
                result_image = result_filename
            except Exception as e:
                error = str(e)
    else:
        if not content_filename:
            error = 'Please upload content image'
        if not style_filename:
            error = 'Please upload style image'

    return render_template('index.html', form=form, result_image=result_image, content_image=content_filename,
                           style_image=style_filename, error=error, current_user=session.get('user'))


@app.route('/auth/register', methods=['POST'])
def auth_register():
    data = request.get_json(silent=True) or {}
    name = (data.get('name') or '').strip()
    email = (data.get('email') or '').strip().lower()
    password = data.get('password') or ''

    if not name or not email or len(password) < 4:
        return jsonify({'ok': False, 'message': 'Enter name, email, and a password (min 4 chars).'}), 400

    users = _load_users()
    if email in users:
        return jsonify({'ok': False, 'message': 'Account already exists. Please sign in.'}), 409

    users[email] = {'name': name, 'password': generate_password_hash(password)}
    _save_users(users)
    session['user'] = {'name': name, 'email': email}
    return jsonify({'ok': True, 'user': session['user']})


@app.route('/auth/login', methods=['POST'])
def auth_login():
    data = request.get_json(silent=True) or {}
    email = (data.get('email') or '').strip().lower()
    password = data.get('password') or ''

    users = _load_users()
    user = users.get(email)
    if not user or not check_password_hash(user['password'], password):
        return jsonify({'ok': False, 'message': 'Invalid email or password.'}), 401

    session['user'] = {'name': user['name'], 'email': email}
    return jsonify({'ok': True, 'user': session['user']})


@app.route('/auth/logout', methods=['POST'])
def auth_logout():
    session.pop('user', None)
    return jsonify({'ok': True})


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory('examples', filename)


if __name__ == '__main__':
    from werkzeug.serving import run_simple
    run_simple('localhost', 5000, app, use_reloader=True, use_debugger=True)






