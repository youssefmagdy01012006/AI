running_stream = False
stop_flag = False


def stop_processing():
    global stop_flag, running_stream
    stop_flag = True
    running_stream = False
    return "⏹ Stopped"

