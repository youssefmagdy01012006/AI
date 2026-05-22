from action_recognition import ActionRecognizer

GLOBAL_ACTION_RECOGNIZER = None


def get_yolo():
    global GLOBAL_ACTION_RECOGNIZER
    if GLOBAL_ACTION_RECOGNIZER is None:
        print("🚀 Lazily loading YOLOv8-Pose...")
        GLOBAL_ACTION_RECOGNIZER = ActionRecognizer()
    return GLOBAL_ACTION_RECOGNIZER

