# Stress Detection in IT Employees

## System Requirements

### Python Environment
- Python 3.8
- See `requirements.txt` for Python package dependencies

### Database Requirements
- WAMP Server
  - Download from: https://www.wampserver.com/en/
  - Version: 3.0.0 or higher
  - Components:
    - Apache 2.4.x
    - MySQL 5.7.x or higher
    - PHP 7.x or higher

### Database Configuration
- Host: localhost
- Username: root
- Password: (empty)
- Database name: stress

### Installation Steps
1. Install WAMP Server
   - Start WAMP Server
   - Verify MySQL service is running

2. Create Database
   - Open phpMyAdmin (http://localhost/phpmyadmin)
   - Create a new database named 'stress'

3. Install Python Dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Run Application
   ```bash
   python app.py
   ```

### Important Notes
- Ensure WAMP Server is running before starting the application
- The application uses port 5000 by default
- Access the web interface at: http://localhost:5000
- Default admin credentials:
  - Username: admin
  - Password: admin123 