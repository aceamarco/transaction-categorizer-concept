#!/usr/bin/env python3
"""
Simple startup script for the Transaction Categorizer web application.
This script ensures all dependencies are available and starts the Flask server.
"""

import sys
import subprocess
import os


def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        "flask",
        "pandas",
        "numpy",
        "scikit-learn",
        "sentence-transformers",
        "torch",
        "transformers",
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n💡 Install them with: pip install -r requirements.txt")
        return False

    return True


def main():
    """Main startup function"""
    print("🚀 Starting Transaction Categorizer Web Application...")
    print("=" * 50)

    # Check if we're in the right directory
    if not os.path.exists("app.py"):
        print(
            "❌ Error: app.py not found. Please run this script from the project directory."
        )
        sys.exit(1)

    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies and try again.")
        sys.exit(1)

    print("✅ All dependencies found!")
    print("🧠 Training ML model with synthetic data...")
    print("🌐 Starting web server...")
    print("\n📱 Open your browser and go to: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 50)

    # Import and run the Flask app
    try:
        from app import app, train_model

        train_model()  # Train the model first
        app.run(debug=True, host="0.0.0.0", port=5000)
    except KeyboardInterrupt:
        print("\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
