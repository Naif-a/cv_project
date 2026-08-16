import pyaudio
import audioop

DEVICE_INDEX = 1
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 3

p = pyaudio.PyAudio()
stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, input=True,
                 input_device_index=DEVICE_INDEX, frames_per_buffer=CHUNK)

print(f"Recording {RECORD_SECONDS}s from device {DEVICE_INDEX} — say something...")
max_volume = 0
for _ in range(int(RATE / CHUNK * RECORD_SECONDS)):
    data = stream.read(CHUNK, exception_on_overflow=False)
    volume = audioop.max(data, 2)
    max_volume = max(max_volume, volume)

stream.stop_stream()
stream.close()
p.terminate()

print(f"Peak volume: {max_volume} (out of 32767)")
if max_volume < 100:
    print("Very low / silent — the mic isn't capturing real audio. "
          "Check Windows microphone privacy settings and default input device.")
else:
    print("Audio is being captured! The issue is likely speech_recognition's "
          "energy threshold, not the microphone itself.")