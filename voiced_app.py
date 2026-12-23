import os
import sys
import threading
import time
import webbrowser


# ==========================================
# VOICED PORTABLE APP LAUNCHER
# ==========================================

if getattr(sys, "frozen", False):

    BASE_DIR = os.path.dirname(
        sys.executable
    )

else:

    BASE_DIR = os.path.dirname(
        os.path.abspath(__file__)
    )


# Make project modules available
if BASE_DIR not in sys.path:

    sys.path.insert(
        0,
        BASE_DIR
    )


# ==========================================
# START VOICED SERVER
# ==========================================

def start_voiced():

    from frontend.frontend_server import (
        start_server
    )

    start_server()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print()
    print("========================================")
    print("          VOICED AI SECURITY")
    print("========================================")
    print()
    print("Starting VOICED...")
    print()

    server_thread = threading.Thread(
        target=start_voiced,
        daemon=True
    )

    server_thread.start()

    time.sleep(3)

    webbrowser.open(
        "http://127.0.0.1:8000"
    )

    print()
    print("VOICED is running.")
    print()
    print("Close this window to stop VOICED.")
    print()

    try:

        while True:

            time.sleep(1)

    except KeyboardInterrupt:

        print()
        print("VOICED stopped.")