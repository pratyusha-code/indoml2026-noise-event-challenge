CLASSES = ["animal", "vehicle_traffic", "human_non_speech", "baby_child",
           "phone_signal_alarm", "singing_music", "appliance_machine"]
CLASS_TO_IDX = {x:i for i,x in enumerate(CLASSES)}
SAMPLE_RATE=16000; CLIP_SECONDS=10; SAMPLES=160000
N_MELS=64; N_FFT=1024; HOP_LENGTH=320; FPS=50; N_FRAMES=500
