from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_mysqldb import MySQL
from datetime import datetime
import os
import cv2
import numpy as np
from werkzeug.utils import secure_filename
from Graphical_Visualisation import Emotion_Analysis
from tensorflow.keras.models import model_from_json
from Emotion import calculate_complex_stress
import tensorflow as tf

# Force TensorFlow to use older NumPy behavior
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Configure GPU memory growth to avoid memory allocation issues
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception as e:
    print("GPU memory configuration failed:", str(e))

# Load model with error handling
try:
    model = model_from_json(open("models.json", "r").read())
    model.load_weights('model_weight.h5')
    print("Model loaded successfully")
except Exception as e:
    print("Error loading model:", str(e))
    model = None

app = Flask(__name__)

# Configure MySQL
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'stress'

# Initialize MySQL
mysql = MySQL(app)

# Configure upload folder and allowed extensions
UPLOAD_FOLDER = 'static'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# After MySQL initialization, add this code to ensure tables are properly structured
def init_db():
    with app.app_context():
        cursor = mysql.connection.cursor()
        
        # Create people table if it doesn't exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS people (
                Id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(255),
                password VARCHAR(255),
                email VARCHAR(255),
                loginid VARCHAR(255),
                status VARCHAR(20) DEFAULT 'pending'
            )
        """)
        
        # Create review table if it doesn't exist
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS review (
                id INT AUTO_INCREMENT PRIMARY KEY,
                sentence VARCHAR(255),
                filename VARCHAR(255),
                userid INT,
                emotion VARCHAR(50),
                upload_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                admin_followup TEXT,
                followup_date DATETIME,
                feedback_sent DATETIME,
                FOREIGN KEY (userid) REFERENCES people(Id)
            )
        """)

        # Add feedback_sent column if it doesn't exist
        cursor.execute("""
            SELECT COUNT(*)
            FROM information_schema.columns 
            WHERE table_name = 'review'
            AND column_name = 'feedback_sent'
        """)
        if cursor.fetchone()[0] == 0:
            cursor.execute("""
                ALTER TABLE review
                ADD COLUMN feedback_sent DATETIME
            """)
        
        # Drop and recreate stress_feedback table to ensure correct structure
        cursor.execute("DROP TABLE IF EXISTS stress_feedback")
        cursor.execute("""
            CREATE TABLE stress_feedback (
                id INT AUTO_INCREMENT PRIMARY KEY,
                stress_level VARCHAR(50),
                emotion_context VARCHAR(50),
                feedback_message TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_modified DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
            )
        """)

        # Insert default feedback templates
        default_templates = [
            # HAPPY EMOTION TEMPLATES
            ('Very Low', 'Happy', 'Dear {name}, you\'re feeling positive and free from stress—fantastic! Keep enjoying this headspace, and if there\'s anything we can do to support your growth, we\'re all ears.'),
            ('Low', 'Happy', 'Dear {name}, you\'re in a good place emotionally and managing your responsibilities well. If something is helping you thrive, please share—we\'d love to reinforce that environment.'),
            ('Moderate', 'Happy', 'Dear {name}, you\'re smiling, but we sense some pressure beneath it. If you\'re juggling too much or need help staying balanced, come talk to us—we\'re here to support you.'),
            ('High', 'Happy', 'Dear {name}, your optimism is impressive under high stress, but we worry it might be wearing thin. Please speak with us—let\'s help you keep that light shining without burning out.'),
            ('Very High', 'Happy', 'Dear {name}, staying upbeat while under extreme pressure can be exhausting. It\'s time to come to us. You deserve consistent support, not just silent resilience.'),

            # SAD EMOTION TEMPLATES
            ('Very Low', 'Sad', 'Dear {name}, you\'re feeling low, but stress isn\'t piling on—yet. These moments matter, and if something\'s off, know that you can always check in with us confidentially.'),
            ('Low', 'Sad', 'Dear {name}, you seem to be in a slightly low mood, even though stress is still manageable. Let\'s talk early—sometimes small frustrations signal something bigger.'),
            ('Moderate', 'Sad', 'Dear {name}, sadness under moderate stress can wear you down over time. Please consider reaching out. We want to ensure you\'re not walking through this alone.'),
            ('High', 'Sad', 'Dear {name}, you\'re carrying emotional weight during a stressful time. Please don\'t stay silent—come speak with us. We want to listen and support you with real solutions.'),
            ('Very High', 'Sad', 'Dear {name}, this level of sadness and strain needs attention now. You must come talk to us. We care deeply about your well-being and are here to walk with you through this.'),

            # ANGRY EMOTION TEMPLATES
            ('Very Low', 'Angry', 'Dear {name}, there\'s a flicker of frustration, but it\'s manageable. If something\'s bothering you—even slightly—let\'s talk early to prevent it from growing.'),
            ('Low', 'Angry', 'Dear {name}, anger may be bubbling under the surface. Please share what\'s on your mind. We\'d rather address issues now than let them fester.'),
            ('Moderate', 'Angry', 'Dear {name}, you seem visibly upset and under pressure. We want to understand what\'s frustrating you. Please come forward and talk with us openly—we\'re listening.'),
            ('High', 'Angry', 'Dear {name}, you\'re clearly under pressure and feeling unheard or misunderstood. Please speak with us directly—your voice matters, and we want to act on it.'),
            ('Very High', 'Angry', 'Dear {name}, intense frustration like this can affect your health and work relationships. You must speak with us urgently. We\'re committed to helping resolve this constructively.'),

            # FEAR EMOTION TEMPLATES
            ('Very Low', 'Fear', 'Dear {name}, you may be feeling a bit uneasy, even though stress is low. If something feels off or unclear, we\'re here to provide reassurance and answers.'),
            ('Low', 'Fear', 'Dear {name}, some anxiety or doubt is showing. Let\'s clear the air—come talk to us. We want to make sure you feel safe and confident in your role.'),
            ('Moderate', 'Fear', 'Dear {name}, fear combined with moderate stress can create serious hesitation. Let\'s walk through it together. We\'re here to help you gain control of the situation.'),
            ('High', 'Fear', 'Dear {name}, high stress and fear often lead to mental overload or burnout. Please talk to us immediately. Your concerns are valid, and we\'ll stand by you to address them.'),
            ('Very High', 'Fear', 'Dear {name}, this much fear and stress is overwhelming and unhealthy. You must reach out to us now. Let us support you before this becomes unmanageable.'),

            # NEUTRAL EMOTION TEMPLATES
            ('Very Low', 'Neutral', 'Dear {name}, you\'re in a neutral state with low stress—stable, but are you truly engaged? If there\'s anything lacking motivation or meaning, we\'re here to explore it with you.'),
            ('Low', 'Neutral', 'Dear {name}, a flat emotional state under mild stress may suggest you\'re going through the motions. Let\'s talk about what might reignite your drive.'),
            ('Moderate', 'Neutral', 'Dear {name}, you\'re holding steady, but something may be draining your energy. Please reach out—your engagement and fulfillment are important to us.'),
            ('High', 'Neutral', 'Dear {name}, we notice you\'re stressed and emotionally distant. Please don\'t withdraw—come see us. Let\'s work to restore your sense of purpose and control.'),
            ('Very High', 'Neutral', 'Dear {name}, this high level of stress paired with emotional numbness is a red flag. We need you to come speak with us as soon as possible. Let\'s intervene before burnout sets in.'),

            # SURPRISED EMOTION TEMPLATES
            ('Very Low', 'Surprised', 'Dear {name}, something unexpected may have occurred, but you seem to be handling it well. Still, if you\'d like to process it with someone, we\'re available to talk.'),
            ('Low', 'Surprised', 'Dear {name}, you\'ve encountered a surprise, and it might be a bit unsettling. Let\'s chat and help you adjust. We want to ensure you\'re not caught off balance.'),
            ('Moderate', 'Surprised', 'Dear {name}, managing new or unexpected situations under moderate stress can be tough. Please reach out—we can help you stabilize and refocus.'),
            ('High', 'Surprised', 'Dear {name}, significant stress paired with unexpected change can be destabilizing. Come talk to us—we\'ll help you regain control and plan your next steps.'),
            ('Very High', 'Surprised', 'Dear {name}, you appear overwhelmed by an unforeseen situation and intense stress. Please speak to us now. You don\'t need to process all of this alone—we\'re here to help.')
        ]
        
        cursor.executemany('INSERT INTO stress_feedback (stress_level, emotion_context, feedback_message) VALUES (%s, %s, %s)', 
                          default_templates)
        
        mysql.connection.commit()
        cursor.close()

# Call init_db() within the app context
with app.app_context():
    init_db()

# Secret key for session
app.secret_key = 'your-secret-key-here'  # Change this to a secure secret key

# Admin credentials
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

# Dictionary to store feedback messages for each combination
FEEDBACK_MESSAGES = {
    # Happy emotion messages
    ('Happy', 'Very Low'): "you're feeling positive and free from stress—fantastic! Keep enjoying this headspace.",
    ('Happy', 'Low'): "you're in a good place emotionally and managing your responsibilities well.",
    ('Happy', 'Moderate'): "you're smiling, but we sense some pressure beneath it. If you need help staying balanced, we're here.",
    ('Happy', 'High'): "your optimism is impressive under high stress, but we worry it might be wearing thin.",
    ('Happy', 'Very High'): "staying upbeat while under extreme pressure can be exhausting. Let's talk about reducing your stress.",

    # Sad emotion messages
    ('Sad', 'Very Low'): "you seem a bit down today, but your stress levels are manageable. We're here if you need to talk.",
    ('Sad', 'Low'): "you appear to be feeling low, though stress isn't too high. Remember we're here to support you.",
    ('Sad', 'Moderate'): "we notice you're feeling down and experiencing moderate stress. Let's work on this together.",
    ('Sad', 'High'): "you're dealing with both emotional weight and high stress. Please don't hesitate to reach out.",
    ('Sad', 'Very High'): "this combination of sadness and high stress needs attention. We're here to help you through this.",

    # Angry emotion messages
    ('Angry', 'Very Low'): "there's some frustration present, but your stress levels are manageable. Let's discuss what's bothering you.",
    ('Angry', 'Low'): "you're showing signs of irritation with low stress. We're here to address any concerns.",
    ('Angry', 'Moderate'): "your frustration is noticeable, and stress is building. Let's work on this together.",
    ('Angry', 'High'): "you're dealing with significant anger and stress. We want to help you address this.",
    ('Angry', 'Very High'): "this level of anger and stress needs immediate attention. Please let us help you manage this.",

    # Fear emotion messages
    ('Fear', 'Very Low'): "you're showing some anxiety, though stress is low. We can help you feel more secure.",
    ('Fear', 'Low'): "there's some worry present, but stress is manageable. Let's work on building your confidence.",
    ('Fear', 'Moderate'): "your anxiety and stress levels suggest you could use some support. We're here to help.",
    ('Fear', 'High'): "you're experiencing significant fear and stress. Let's work together to address your concerns.",
    ('Fear', 'Very High'): "this combination of fear and high stress needs immediate attention. We're here to support you.",

    # Neutral emotion messages
    ('Neutral', 'Very Low'): "you seem emotionally neutral with low stress. Let's ensure you're feeling engaged and motivated.",
    ('Neutral', 'Low'): "while your stress is low, you seem somewhat detached. We're here to help you stay connected.",
    ('Neutral', 'Moderate'): "your neutral state and moderate stress might indicate emotional fatigue. Let's discuss this.",
    ('Neutral', 'High'): "we notice you're stressed and emotionally distant. Please don't withdraw—come see us. Let's work to restore your sense of purpose and control.",
    ('Neutral', 'Very High'): "your emotional detachment and very high stress need attention. Please let us help.",

    # Surprised emotion messages
    ('Surprised', 'Very Low'): "something unexpected caught your attention, but stress is low. We're here to discuss any concerns.",
    ('Surprised', 'Low'): "you seem taken aback by something, though stress is manageable. Let's talk about it.",
    ('Surprised', 'Moderate'): "this unexpected situation is causing some stress. We can help you process this.",
    ('Surprised', 'High'): "you're dealing with unexpected challenges and high stress. Let's work through this together.",
    ('Surprised', 'Very High'): "this surprising situation is causing significant stress. We're here to help you manage this."
}

# Admin routes
@app.route('/admin')
def admin():
    if 'admin_logged_in' in session:
        return redirect(url_for('admin_dashboard'))
    return redirect(url_for('admin_login'))

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if 'admin_logged_in' in session:
        return redirect(url_for('admin_dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid admin credentials')
            return redirect(url_for('admin_login'))
            
    return render_template('admin_login.html')

@app.route('/admin/dashboard')
def admin_dashboard():
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    # Get statistics for dashboard
    cursor = mysql.connection.cursor()
    
    # Get total users
    cursor.execute('SELECT COUNT(*) FROM people')
    total_users = cursor.fetchone()[0]
    
    # Get total images analyzed
    cursor.execute('SELECT COUNT(*) FROM review')
    total_images = cursor.fetchone()[0]
    
    # Get high stress cases
    cursor.execute('SELECT COUNT(*) FROM review WHERE sentence LIKE "%High%" OR sentence LIKE "%Very High%"')
    high_stress_count = cursor.fetchone()[0]
    
    # Get active users today
    today = datetime.now().strftime('%Y-%m-%d')
    cursor.execute('SELECT COUNT(DISTINCT userid) FROM review WHERE DATE(upload_date) = %s', [today])
    active_today = cursor.fetchone()[0]
    
    # Get all stress detection entries with user information
    cursor.execute('''
        SELECT 
            r.id,
            p.username,
            r.filename,
            r.upload_date,
            r.sentence as stress_level,
            p.email,
            p.loginid as company
        FROM review r
        JOIN people p ON r.userid = p.Id
        ORDER BY r.upload_date DESC
    ''')
    
    stress_entries = []
    for row in cursor.fetchall():
        stress_entries.append({
            'id': row[0],
            'username': row[1],
            'filename': row[2],
            'upload_date': row[3].strftime('%Y-%m-%d %H:%M:%S'),
            'stress_level': row[4],
            'email': row[5],
            'employee_id': row[6]  # Keep this as employee_id for backward compatibility
        })
    
    cursor.close()
    
    return render_template('admin_dashboard.html',
                         total_users=total_users,
                         total_images=total_images,
                         high_stress_count=high_stress_count,
                         active_today=active_today,
                         stress_entries=stress_entries)

@app.route('/admin/user/<int:user_id>')
def admin_view_user(user_id):
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('SELECT * FROM people WHERE Id = %s', (user_id,))
    user = cursor.fetchone()
    
    if not user:
        flash('User not found')
        return redirect(url_for('admin_dashboard'))
    
    # Get user's stress history
    cursor.execute('''
        SELECT upload_date, sentence as stress_level, filename
        FROM review
        WHERE userid = %s
        ORDER BY upload_date DESC
    ''', (user_id,))
    stress_history = cursor.fetchall()
    
    cursor.close()
    
    return render_template('admin_user.html', user=user, stress_history=stress_history)

@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
def admin_delete_user(user_id):
    if 'admin_logged_in' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    cursor = mysql.connection.cursor()
    
    # Delete user's reviews first (due to foreign key constraint)
    cursor.execute('DELETE FROM review WHERE userid = %s', (user_id,))
    
    # Delete user
    cursor.execute('DELETE FROM people WHERE Id = %s', (user_id,))
    mysql.connection.commit()
    cursor.close()
    
    flash('User and associated data deleted successfully')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/logout')
def admin_logout():
    session.pop('admin_logged_in', None)
    return redirect(url_for('admin_login'))

@app.route('/admin/delete/<int:entry_id>', methods=['POST'])
def admin_delete_entry(entry_id):
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    try:
        # Get the filename before deleting the entry
        cur = mysql.connection.cursor()
        cur.execute("SELECT filename FROM review WHERE id = %s", (entry_id,))
        result = cur.fetchone()
        
        if result:
            filename = result[0]
            # Delete the image file if it exists
            if filename:
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                if os.path.exists(file_path):
                    os.remove(file_path)
            
            # Delete the database entry
            cur.execute("DELETE FROM review WHERE id = %s", (entry_id,))
            mysql.connection.commit()
            flash('Entry deleted successfully!', 'success')
        else:
            flash('Entry not found!', 'error')
            
        cur.close()
    except Exception as e:
        flash(f'Error deleting entry: {str(e)}', 'error')
    
    return redirect(url_for('admin_dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Check if these are admin credentials
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['admin_logged_in'] = True
            return redirect(url_for('admin_dashboard'))
        
        # Regular user login logic
        cursor = mysql.connection.cursor()
        cursor.execute('SELECT * FROM people WHERE username = %s AND password = %s AND status = "approved"', (username, password))
        user = cursor.fetchone()
        cursor.close()

        if user:
            session['loggedin'] = True
            session['Id'] = user[0]  # First column is Id
            session['username'] = user[1]  # Second column is username
            return redirect(url_for('index'))
        else:
            # Check if user exists but not approved
            cursor = mysql.connection.cursor()
            cursor.execute('SELECT status FROM people WHERE username = %s AND password = %s', (username, password))
            status = cursor.fetchone()
            cursor.close()
            
            if status and status[0] == 'pending':
                flash('Your account is pending admin approval. Please wait for approval.')
            else:
                flash('Incorrect username/password! Please login with correct credentials')
            return redirect(url_for('login'))
            
    return render_template('login.html')

@app.route('/uploadimage', methods=['POST'])
def uploadimage():
    if 'loggedin' not in session:
        flash('Please login first')
        return redirect(url_for('login'))
        
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(url_for('index'))

        file = request.files['file']

        if file.filename == '':
            flash('No selected file')
            return redirect(url_for('index'))

        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                # Use the Emotion_Analysis function
                result = Emotion_Analysis(filename)
                if len(result) == 1:
                    return render_template('NoDetection.html', orig=result[0])
                
                # Get the detected emotion
                emotion = result[3]
                print(f"Detected emotion: {emotion}")  # Debug log
                
                # Load and process image for confidence calculation
                img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (48, 48))
                img = np.array(img)
                img = img.reshape(1, 48, 48, 1)
                img = img / 255.0
                
                # Get prediction confidence
                predictions = model.predict(img)
                confidence = float(predictions[0][np.argmax(predictions[0])])
                print(f"Confidence: {confidence}")  # Debug log
                
                # Calculate complex stress level
                stress_level = calculate_complex_stress(emotion, confidence, predictions)
                print(f"Calculated stress level: {stress_level}")  # Debug log
                
                # Store in database
                cur = mysql.connection.cursor()    
                cur.execute("INSERT INTO review(sentence, filename, userid, emotion, upload_date) VALUES (%s, %s, %s, %s, NOW())", 
                          (stress_level, filename, session['Id'], emotion))
                mysql.connection.commit()
                cur.close()
                
                flash('Image uploaded successfully! An administrator will review your results.')
                return redirect(url_for('userdetail'))
                
            except Exception as e:
                print("Error in uploadimage:", str(e))  # Debug log
                flash('Error processing image. Please try again.')
                return redirect(url_for('userdetail'))
                
    return redirect(url_for('userdetail'))

@app.route('/')
def home():
    return render_template('first.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    msg = ''
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        company = request.form['company']
        
        cursor = mysql.connection.cursor()
        cursor.execute('SELECT * FROM people WHERE username = %s', (username,))
        account = cursor.fetchone()
        
        if account:
            msg = 'Account already exists!'
        elif not username or not password or not email:
            msg = 'Please fill out the form!'
        else:
            cursor.execute('INSERT INTO people (username, password, email, loginid, status) VALUES (%s, %s, %s, %s, %s)', 
                         (username, password, email, company, 'pending'))
            mysql.connection.commit()
            cursor.close()
            flash('Registration successful! Please wait for admin approval before logging in. You will receive a notification once your account is approved.')
            return redirect(url_for('login'))
            
    return render_template('register.html', msg=msg)

@app.route('/index')
def index():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/userdetail')
def userdetail():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
        
    cur = mysql.connection.cursor()
    cur.execute("""
        SELECT r.id, r.filename, r.upload_date, r.sentence, r.admin_followup, r.followup_date, r.feedback_sent
        FROM review r 
        WHERE r.userid = %s 
        ORDER BY r.upload_date DESC
    """, (session['Id'],))
    rows = cur.fetchall()
    cur.close()
    
    formatted_data = []
    for row in rows:
        formatted_row = {
            'id': row[0],
            'filename': row[1],
            'upload_date': row[2].strftime('%Y-%m-%d %H:%M:%S') if row[2] else '',
            'stress_level': row[3],
            'admin_followup': row[4],
            'followup_date': row[5].strftime('%Y-%m-%d %H:%M:%S') if row[5] else '',
            'feedback_sent': row[6] is not None
        }
        formatted_data.append(formatted_row)
    
    return render_template('userdetail.html', data=formatted_data)

@app.route('/delete/<int:entry_id>', methods=['GET', 'POST'])
def delete_entry(entry_id):
    if 'loggedin' not in session:
        return redirect(url_for('login'))
    
    try:
        # Get the filename before deleting the entry
        cur = mysql.connection.cursor()
        cur.execute("SELECT filename FROM review WHERE id = %s AND userid = %s", (entry_id, session['Id']))
        result = cur.fetchone()
        
        if result:
            filename = result[0]
            # Delete the image file if it exists
            if filename:
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                if os.path.exists(file_path):
                    os.remove(file_path)
            
            # Delete the database entry
            cur.execute("DELETE FROM review WHERE id = %s AND userid = %s", (entry_id, session['Id']))
            mysql.connection.commit()
            flash('Entry deleted successfully!', 'success')
        else:
            flash('Entry not found or unauthorized!', 'error')
            
        cur.close()
    except Exception as e:
        flash(f'Error deleting entry: {str(e)}', 'error')
    
    return redirect(url_for('userdetail'))

@app.route('/logout')
def logout():
    # Remove session data
    session.clear()
    # Redirect to login page
    return redirect(url_for('login'))

@app.route('/admin/pending_users')
def admin_pending_users():
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('SELECT Id, username, email, loginid, status FROM people WHERE status = "pending"')
    pending_users = cursor.fetchall()
    cursor.close()
    
    return render_template('admin_pending_users.html', pending_users=pending_users)

@app.route('/admin/approve_user/<int:user_id>')
def admin_approve_user(user_id):
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('UPDATE people SET status = "approved" WHERE Id = %s', (user_id,))
    mysql.connection.commit()
    cursor.close()
    
    flash('User has been approved successfully')
    return redirect(url_for('admin_pending_users'))

@app.route('/admin/reject_user/<int:user_id>')
def admin_reject_user(user_id):
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('UPDATE people SET status = "rejected" WHERE Id = %s', (user_id,))
    mysql.connection.commit()
    cursor.close()
    
    flash('User has been rejected')
    return redirect(url_for('admin_pending_users'))

@app.route('/admin/feedback')
def admin_feedback():
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('SELECT * FROM stress_feedback ORDER BY stress_level, created_at DESC')
    feedback_templates = cursor.fetchall()
    cursor.close()
    
    # Format the templates to include formatted date
    formatted_templates = []
    for template in feedback_templates:
        formatted_template = list(template)
        # Handle date formatting safely
        try:
            if isinstance(template[3], str):
                # If it's already a string, just use it as is
                formatted_template[3] = template[3]
            elif template[3]:
                # If it's a datetime object, format it
                formatted_template[3] = template[3].strftime('%Y-%m-%d %H:%M')
            else:
                # If it's None or any other type
                formatted_template[3] = 'N/A'
        except:
            formatted_template[3] = str(template[3]) if template[3] else 'N/A'
        formatted_templates.append(formatted_template)
    
    stress_levels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
    return render_template('admin_feedback.html', 
                         feedback_templates=formatted_templates, 
                         stress_levels=stress_levels)

@app.route('/admin/feedback/add', methods=['POST'])
def admin_add_feedback():
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    stress_level = request.form.get('stress_level')
    emotion_context = request.form.get('emotion_context')
    feedback_message = request.form.get('feedback_message')
    
    if stress_level and emotion_context and feedback_message:
        cursor = mysql.connection.cursor()
        cursor.execute('INSERT INTO stress_feedback (stress_level, emotion_context, feedback_message) VALUES (%s, %s, %s)',
                      (stress_level, emotion_context, feedback_message))
        mysql.connection.commit()
        cursor.close()
        flash('Feedback template added successfully!')
    else:
        flash('Please fill in all fields!')
    
    return redirect(url_for('admin_feedback'))

@app.route('/admin/feedback/delete/<int:feedback_id>')
def admin_delete_feedback(feedback_id):
    if 'admin_logged_in' not in session:
        return redirect(url_for('admin_login'))
    
    cursor = mysql.connection.cursor()
    cursor.execute('DELETE FROM stress_feedback WHERE id = %s', (feedback_id,))
    mysql.connection.commit()
    cursor.close()
    
    flash('Feedback template deleted successfully!')
    return redirect(url_for('admin_feedback'))

@app.route('/admin/add_followup/<int:entry_id>', methods=['POST'])
def add_followup(entry_id):
    if 'loggedin' not in session:
        return jsonify({'success': False, 'error': 'Not logged in'}), 401
        
    followup_message = request.form.get('followup_message')
    if not followup_message:
        return jsonify({'success': False, 'error': 'No message provided'}), 400
        
    cur = mysql.connection.cursor()
    try:
        cur.execute("""
            UPDATE review 
            SET admin_followup = %s, followup_date = CURRENT_TIMESTAMP 
            WHERE id = %s
        """, (followup_message, entry_id))
        mysql.connection.commit()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        cur.close()

@app.route('/admin/send_feedback/<int:entry_id>', methods=['POST'])
def send_feedback(entry_id):
    if 'admin_logged_in' not in session:
        return jsonify({'success': False, 'error': 'Not logged in'}), 401
        
    try:
        cur = mysql.connection.cursor()
        
        # Get user email and feedback details
        cur.execute("""
            SELECT p.email, p.username, r.sentence
            FROM review r
            JOIN people p ON r.userid = p.Id
            WHERE r.id = %s
        """, (entry_id,))
        result = cur.fetchone()
        
        if not result:
            return jsonify({'success': False, 'error': 'Entry not found'}), 404
            
        email, username, stress_level = result
        
        # Get the feedback message
        stress_level_clean = stress_level.split('-')[0].strip()
        emotion = "Neutral"  # Default emotion
        for e in ["Happy", "Sad", "Angry", "Fear", "Neutral", "Surprised"]:
            if e.lower() in stress_level.lower():
                emotion = e
                break
        
        cur.execute("""
            SELECT feedback_message 
            FROM stress_feedback 
            WHERE stress_level = %s AND emotion_context = %s
        """, (stress_level_clean, emotion))
        feedback_result = cur.fetchone()
        
        if feedback_result:
            feedback_message = feedback_result[0].format(name=username)
        else:
            feedback_message = f"Dear {username}, based on your recent stress assessment, your stress level appears to be {stress_level_clean}. We're here to support you and ensure your well-being."
        
        # Get any follow-up message
        followup_message = request.form.get('followup_message', '').strip()
        
        # Update the review entry with feedback sent timestamp and follow-up if provided
        if followup_message:
            cur.execute("""
                UPDATE review 
                SET feedback_sent = CURRENT_TIMESTAMP,
                    admin_followup = %s,
                    followup_date = CURRENT_TIMESTAMP
                WHERE id = %s
            """, (followup_message, entry_id))
        else:
            cur.execute("""
                UPDATE review 
                SET feedback_sent = CURRENT_TIMESTAMP
                WHERE id = %s
            """, (entry_id,))
        
        mysql.connection.commit()
        
        return jsonify({
            'success': True,
            'message': 'Feedback sent successfully',
            'feedback': feedback_message,
            'followup': followup_message if followup_message else None
        })
        
    except Exception as e:
        print(f"Error in send_feedback: {str(e)}")  # Debug log
        return jsonify({'success': False, 'error': str(e)}), 500
    finally:
        cur.close()

@app.route('/get_feedback/<int:entry_id>')
def get_feedback(entry_id):
    try:
        if not ('loggedin' in session or 'admin_logged_in' in session):
            print("User not logged in")  # Debug log
            return jsonify({'error': 'Authentication required'}), 401
            
        cur = mysql.connection.cursor()
        
        try:
            # Get review details
            cur.execute("""
                SELECT r.sentence, r.admin_followup, r.followup_date, r.feedback_sent, p.username 
                FROM review r 
                JOIN people p ON r.userid = p.Id
                WHERE r.id = %s
            """, (entry_id,))
            result = cur.fetchone()
            
            if not result:
                print(f"No entry found for ID: {entry_id}")  # Debug log
                return jsonify({'error': 'Entry not found'}), 404
            
            sentence, admin_followup, followup_date, feedback_sent, username = result
            
            # Extract stress level and determine emotion
            stress_level = sentence.split('-')[0].strip()
            emotion = "Neutral"  # Default emotion
            for e in ["Happy", "Sad", "Angry", "Fear", "Neutral", "Surprised"]:
                if e.lower() in sentence.lower():
                    emotion = e
                    break
            
            # Get the appropriate feedback message
            cur.execute("""
                SELECT feedback_message 
                FROM stress_feedback 
                WHERE stress_level = %s AND emotion_context = %s
            """, (stress_level, emotion))
            feedback_result = cur.fetchone()
            
            if feedback_result:
                feedback_message = feedback_result[0].format(name=username)
            else:
                feedback_message = f"Dear {username}, based on your recent stress assessment, your stress level appears to be {stress_level}. We're here to support you and ensure your well-being."
            
            response_data = {
                'feedback': feedback_message,
                'admin_followup': admin_followup if admin_followup else None,
                'followup_date': followup_date.strftime('%Y-%m-%d %H:%M:%S') if followup_date else None,
                'feedback_sent': feedback_sent.strftime('%Y-%m-%d %H:%M:%S') if feedback_sent else None
            }
            return jsonify(response_data)
            
        finally:
            cur.close()
            
    except Exception as e:
        print(f"Error in get_feedback: {str(e)}")  # Debug log
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/user/feedback')
def user_feedback_dashboard():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
        
    cur = mysql.connection.cursor()
    cur.execute("""
        SELECT r.id, r.filename, r.upload_date, r.sentence, r.admin_followup, r.followup_date, r.feedback_sent
        FROM review r 
        WHERE r.userid = %s AND (r.feedback_sent IS NOT NULL OR r.admin_followup IS NOT NULL)
        ORDER BY r.upload_date DESC
    """, (session['Id'],))
    feedback_entries = cur.fetchall()
    cur.close()
    
    formatted_feedback = []
    for entry in feedback_entries:
        formatted_entry = {
            'id': entry[0],
            'filename': entry[1],
            'upload_date': entry[2].strftime('%Y-%m-%d %H:%M:%S') if entry[2] else '',
            'stress_level': entry[3],
            'admin_followup': entry[4],
            'followup_date': entry[5].strftime('%Y-%m-%d %H:%M:%S') if entry[5] else '',
            'feedback_sent': entry[6].strftime('%Y-%m-%d %H:%M:%S') if entry[6] else ''
        }
        formatted_feedback.append(formatted_entry)
    
    return render_template('user_feedback_dashboard.html', feedback_entries=formatted_feedback)

if __name__ == '__main__':
    app.run(debug=True) 