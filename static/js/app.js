class VoiceAssistant {
    constructor() {
        this.isRecording = false;
        this.mediaRecorder = null;
        this.audioChunks = [];
        
        this.initializeElements();
        this.initializeEventListeners();
        this.checkHealth();
        this.autoResizeTextarea();
    }

    initializeElements() {
        this.recordButton = document.getElementById('recordButton');
        this.messageInput = document.getElementById('messageInput');
        this.sendButton = document.getElementById('sendButton');
        this.chatMessages = document.getElementById('chatMessages');
        this.statusText = document.getElementById('statusText');
        this.alertsContainer = document.getElementById('alertsContainer');
        this.healthStatus = document.getElementById('healthStatus');
    }

    initializeEventListeners() {
        // Voice recording
        this.recordButton.addEventListener('click', () => this.toggleRecording());
        
        // Send message
        this.sendButton.addEventListener('click', () => this.sendMessage());
        this.messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });
        
        // Auto-resize textarea
        this.messageInput.addEventListener('input', () => this.autoResizeTextarea());
    }

    autoResizeTextarea() {
        this.messageInput.style.height = 'auto';
        this.messageInput.style.height = Math.min(this.messageInput.scrollHeight, 120) + 'px';
    }

    async toggleRecording() {
        if (!this.isRecording) {
            await this.startRecording();
        } else {
            await this.stopRecording();
        }
    }

    async startRecording() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: 16000,
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true
                }
            });

            this.mediaRecorder = new MediaRecorder(stream, {
                mimeType: 'audio/webm;codecs=opus'
            });

            this.audioChunks = [];
            this.isRecording = true;

            this.mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    this.audioChunks.push(event.data);
                }
            };

            this.mediaRecorder.onstop = () => this.processRecording();

            this.mediaRecorder.start();
            this.updateRecordingUI(true);

        } catch (error) {
            console.error('Recording error:', error);
            this.showAlert('Microphone access denied. Please check permissions.', 'error');
        }
    }

    async stopRecording() {
        if (this.mediaRecorder && this.isRecording) {
            this.mediaRecorder.stop();
            this.mediaRecorder.stream.getTracks().forEach(track => track.stop());
            this.isRecording = false;
            this.updateRecordingUI(false);
        }
    }

    updateRecordingUI(recording) {
        if (recording) {
            this.recordButton.classList.add('recording');
            this.statusText.textContent = 'Recording... Click to stop';
        } else {
            this.recordButton.classList.remove('recording');
            this.statusText.textContent = 'Processing...';
        }
    }

    async processRecording() {
        try {
            const audioBlob = new Blob(this.audioChunks, { type: 'audio/webm' });
            const reader = new FileReader();

            reader.onload = async (e) => {
                const base64Audio = e.target.result;
                await this.transcribeAndSend(base64Audio);
            };

            reader.readAsDataURL(audioBlob);
        } catch (error) {
            console.error('Processing error:', error);
            this.showAlert('Failed to process recording', 'error');
            this.resetVoiceUI();
        }
    }

    async transcribeAndSend(audioData) {
        try {
            // Step 1: Transcribe
            const transcribeResponse = await fetch('/transcribe', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ audio: audioData })
            });

            const transcribeResult = await transcribeResponse.json();

            if (transcribeResult.success && transcribeResult.text.trim()) {
                const transcription = transcribeResult.text.trim();
                
                // Step 2: Send to AI
                this.addMessage(transcription, 'user');
                this.statusText.textContent = 'Getting AI response...';
                
                await this.sendToAI(transcription);
                
            } else {
                this.showAlert('No speech detected. Please try again.', 'warning');
            }
        } catch (error) {
            console.error('Transcription error:', error);
            this.showAlert('Speech recognition failed', 'error');
        } finally {
            this.resetVoiceUI();
        }
    }

    async sendMessage() {
        const message = this.messageInput.value.trim();
        if (!message) return;

        this.addMessage(message, 'user');
        this.messageInput.value = '';
        this.autoResizeTextarea();
        
        await this.sendToAI(message);
    }

    async sendToAI(message) {
        this.sendButton.disabled = true;
        this.sendButton.innerHTML = '<div class="loading"></div>';

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: message })
            });

            const result = await response.json();

            if (result.success) {
                this.addMessage(result.reply, 'assistant');
            } else {
                throw new Error(result.error || 'AI response failed');
            }
        } catch (error) {
            console.error('Chat error:', error);
            this.addMessage('Sorry, I encountered an error. Please try again.', 'assistant');
            this.showAlert('Failed to get AI response', 'error');
        } finally {
            this.sendButton.disabled = false;
            this.sendButton.innerHTML = `
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <line x1="22" y1="2" x2="11" y2="13"></line>
                    <polygon points="22,2 15,22 11,13 2,9"></polygon>
                </svg>
            `;
        }
    }

    addMessage(content, type) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${type}`;

        // No emojis - using text labels instead
        const avatar = type === 'user' ? 'You' : 'AI';
        
        messageDiv.innerHTML = `
            <div class="message-content">
                <div class="avatar">${avatar}</div>
                <div class="text">${this.escapeHtml(content)}</div>
            </div>
        `;

        this.chatMessages.appendChild(messageDiv);
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }

    resetVoiceUI() {
        this.statusText.textContent = 'Click to speak';
    }

    showAlert(message, type = 'success') {
        const alert = document.createElement('div');
        alert.className = `alert ${type}`;
        alert.textContent = message;

        this.alertsContainer.appendChild(alert);

        setTimeout(() => {
            alert.style.opacity = '0';
            setTimeout(() => alert.remove(), 300);
        }, 4000);
    }

    async checkHealth() {
        try {
            const response = await fetch('/health');
            const result = await response.json();

            if (result.status === 'healthy') {
                this.healthStatus.textContent = 'Connected';
            } else {
                this.healthStatus.textContent = 'Partial connection';
            }
        } catch (error) {
            this.healthStatus.textContent = 'Connection failed';
        }
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
}

// Initialize when page loads
document.addEventListener('DOMContentLoaded', () => {
    new VoiceAssistant();
});
