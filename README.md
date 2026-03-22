# Chau: AI Audio Processing and Generation Service

Chau is a high-performance web service that transcribes audio in real-time and generates intelligent, human-like responses using state-of-the-art AI models. It leverages the speed of the Groq API for language generation and the accuracy of Whisper for speech-to-text.

## Features

- **Fast Speech-to-Text**: Utilizes OpenAI's Whisper model for accurate English audio transcription.
- **Real-Time LLM Responses**: Integrates with the Groq API to generate text responses with very low latency.
- **Streaming API**: Streams responses back to the client as they are generated, perfect for interactive applications.
- **Web Server**: Built as a robust Flask web service for easy integration.
- **Asynchronous Processing**: Uses a worker pool to handle heavy tasks like transcription and AI inference without blocking.
- **Highly Configurable**: All major components can be configured via `config.json`.

## Architecture Overview

The application follows a simple yet powerful workflow:

1.  A client sends an audio file to the server's API endpoint.
2.  The server places the audio processing task into a queue.
3.  A background worker picks up the task.
4.  The worker uses the **Whisper** model to transcribe the audio into text.
5.  The resulting text is sent as a prompt to the **Groq API**.
6.  The server streams the LLM's response back to the client in real-time.

## Configuration

All application settings are managed in the `config.json` file.

> **SECURITY WARNING**: Do not hardcode sensitive information like API keys or secret keys in `config.json`. Load them from environment variables or a secure vault in your production environment.

The configuration is split into the following sections:

- `whisper`: Settings for the Whisper speech-to-text model (e.g., `model_size`, `device`).
- `groq`: Credentials and parameters for the Groq API (e.g., `api_key`, `model`, `temperature`).
- `audio`: Constraints for incoming audio files (e.g., `max_duration`, `max_file_size`).
- `server`: Web server settings (e.g., `host`, `port`, `secret_key`).
- `processing`: Parameters for the background worker pool (e.g., `max_workers`, `task_timeout`).

## Getting Started

### Prerequisites

- Python 3.8+
- An API key from Groq

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repository-url>
    cd chau
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the dependencies:**
    *(Assuming a `requirements.txt` file exists)*
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure your environment:**
    -   Copy the `config.json` file.
    -   **Crucially, set your Groq API key and a strong server secret key as environment variables.**

    **Example for Linux/macOS:**
    ```bash
    export GROQ_API_KEY="gsk_..."
    export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(16))')"
    ```

    **Example for Windows (Command Prompt):**
    ```cmd
    set GROQ_API_KEY="gsk_..."
    set SECRET_KEY="a_very_strong_and_random_secret_key"
    ```

    The application is already configured to prioritize these environment variables over the values in `config.json`.

### Running the Application

*(Assuming the main script is `app.py`)*

```bash
python app.py
```

The server should now be running on `http://0.0.0.0:5000`.

## API Endpoints

The server exposes several endpoints for interacting with the service.

### `POST /transcribe`

Transcribes audio data sent in a JSON payload.

**Example using `curl`:**
*(Note: This endpoint expects base64 encoded audio data, not a file upload.)*
```bash
curl -X POST http://localhost:5000/transcribe \
-H "Content-Type: application/json" \
-d '{"audio": "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA"}'
```

### `POST /chat/stream`

Sends a message to the LLM and streams the response back.

**Example using `curl`:**
```bash
curl -X POST http://localhost:5000/chat/stream \
-H "Content-Type: application/json" \
-d '{"message": "Hello, what is the capital of France?", "context": "The user is asking a geography question."}'
```

### `GET /health`

Checks the health and status of the application and its components (Whisper and Groq).

**Example using `curl`:**
```bash
curl http://localhost:5000/health
```

### Other Endpoints

- `GET /`: Serves the `index.html` page.
- `POST /chat`: Non-streaming chat endpoint.
- `POST /analyze`: Analyzes a piece of text using the LLM.
- `GET /test_groq`: Specifically tests the connection to the Groq API.
- `GET /config`: View the current (non-sensitive) server configuration.

---
