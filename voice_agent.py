import speech_recognition as sr

from agent import handle_command


def listen_for_command(recognizer: sr.Recognizer, mic: sr.Microphone) -> str:
    """
    Push-to-talk: waits for Enter, records a few seconds of audio,
    and returns the transcribed text (empty string if nothing understood).
    """
    input("Press Enter, then speak your command...")
    with mic as source:
        print("Listening...")
        audio = recognizer.listen(source, timeout=8, phrase_time_limit=6)

    try:
        text = recognizer.recognize_google(audio)
        print(f"Heard: '{text}'")
        return text
    except sr.UnknownValueError:
        print("Agent: sorry, I couldn't understand that.")
        return ""
    except sr.RequestError as e:
        print(f"Agent: speech recognition service error: {e}")
        return ""


def main():
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300
    recognizer.dynamic_energy_threshold = False
    mic = sr.Microphone(device_index=1, sample_rate=16000, chunk_size=1024)

    print("Voice agent ready. Say a command (e.g. 'open camera'), or say 'exit' to quit.")
    running = True
    while running:
        try:
            command = listen_for_command(recognizer, mic)
        except (EOFError, KeyboardInterrupt):
            print("\nAgent: shutting down. Goodbye.")
            break
        running = handle_command(command)


if __name__ == "__main__":
    main()