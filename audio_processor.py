import base64
import os
import tempfile
import threading
import time
import logging
from typing import Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class AudioProcessor:
    """Enhanced audio processing and Whisper transcription"""
    
    def __init__(self, config_manager):
        self.config = config_manager
        self.model = None
        self.model_lock = threading.Lock()
        self.model_load_time = None
        
        # Initialize thread pool
        max_workers = self.config.get('processing', 'max_workers', 8)
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers, 
            thread_name_prefix="whisper-"
        )
        
        logger.info(f"🎵 Audio processor initialized with {max_workers} workers")
    
    def get_whisper_model(self):
        """Thread-safe Whisper model initialization"""
        if self.model is None:
            with self.model_lock:
                if self.model is None:  # Double-check locking
                    try:
                        start_time = time.time()
                        whisper_config = self.config.get_whisper_config()
                        
                        logger.info(f"🔄 Loading Whisper model: {whisper_config['model_size']}")
                        
                        from faster_whisper import WhisperModel
                        
                        model_kwargs = {
                            'model_size_or_path': whisper_config['model_size'],
                            'device': whisper_config['device'],
                            'compute_type': whisper_config['compute_type'],
                            'cpu_threads': min(8, os.cpu_count() or 4),
                            'num_workers': 1
                        }
                        
                        # Enhanced model directory handling
                        if whisper_config['model_directory']:
                            model_kwargs['download_root'] = whisper_config['model_directory']
                            os.environ['HF_HOME'] = whisper_config['model_directory']
                            os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(
                                whisper_config['model_directory'], "hub"
                            )
                            logger.info(f"📁 Using model directory: {whisper_config['model_directory']}")
                        
                        self.model = WhisperModel(**model_kwargs)
                        self.model_load_time = time.time() - start_time
                        logger.info(f"✅ Whisper model loaded successfully in {self.model_load_time:.2f}s")
                        
                    except ImportError as e:
                        logger.error("❌ faster-whisper not installed")
                        raise Exception("Install faster-whisper: pip install faster-whisper")
                    except Exception as e:
                        logger.error(f"❌ Model loading failed: {e}")
                        raise e
        return self.model
    
    def validate_audio_data(self, audio_data: str) -> bytes:
        """Enhanced audio data validation and processing"""
        try:
            audio_config = self.config.get_audio_config()
            
            # Handle base64 encoded audio
            if ',' in audio_data:
                header, data = audio_data.split(',', 1)
                audio_bytes = base64.b64decode(data)
                
                # Extract mime type from header
                mime_type = header.split(';')[0].split(':')[1] if ':' in header else 'unknown'
                logger.info(f"🎵 Audio format: {mime_type}")
            else:
                audio_bytes = base64.b64decode(audio_data)
                mime_type = 'unknown'
            
            logger.info(f"🎵 Audio size: {len(audio_bytes):,} bytes")
            
            # Validate size limits
            max_size = audio_config.get('max_file_size', 50 * 1024 * 1024)
            if len(audio_bytes) > max_size:
                raise ValueError(f"Audio too large: {len(audio_bytes)} bytes (max: {max_size})")
            
            if len(audio_bytes) < 1000:  # Minimum 1KB
                raise ValueError(f"Audio too small: {len(audio_bytes)} bytes")
            
            return audio_bytes
        except Exception as e:
            logger.error(f"❌ Audio validation failed: {e}")
            raise e
    
    def transcribe_with_whisper(self, audio_bytes: bytes) -> Dict[str, Any]:
        """Enhanced Whisper transcription with better error handling"""
        model = self.get_whisper_model()
        whisper_config = self.config.get_whisper_config()
        
        # Create temporary file with proper extension detection
        temp_suffix = '.webm'  # Default
        if audio_bytes[:4] == b'RIFF':
            temp_suffix = '.wav'
        elif audio_bytes[:3] == b'ID3' or audio_bytes[:2] == b'\xff\xfb':
            temp_suffix = '.mp3'
        elif audio_bytes[:4] == b'fLaC':
            temp_suffix = '.flac'
        elif audio_bytes[:4] == b'OggS':
            temp_suffix = '.ogg'
        
        temp_file = None
        try:
            with tempfile.NamedTemporaryFile(suffix=temp_suffix, delete=False) as f:
                f.write(audio_bytes)
                temp_file = f.name
            
            logger.info(f"🔄 Transcribing {temp_file} ({len(audio_bytes):,} bytes)")
            
            # Enhanced transcription parameters
            transcribe_options = {
                'beam_size': 3 if whisper_config['model_size'] == 'base' else 1,
                'temperature': 0.0,
                'language': whisper_config['language'] if whisper_config['language'] != 'auto' else None,
                'vad_filter': True,
                'vad_parameters': dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=400
                ),
                'without_timestamps': False,
                'word_timestamps': False,
                'condition_on_previous_text': False,
                'no_speech_threshold': 0.6,
                'log_prob_threshold': -1.0,
                'compression_ratio_threshold': 2.4
            }
            
            # Perform transcription
            segments, info = model.transcribe(temp_file, **transcribe_options)
            
            # Enhanced text extraction
            transcription_parts = []
            segment_count = 0
            total_duration = 0
            
            for segment in segments:
                text = segment.text.strip()
                if text:
                    transcription_parts.append(text)
                    segment_count += 1
                    total_duration = max(total_duration, getattr(segment, 'end', 0))
            
            transcription = " ".join(transcription_parts).strip()
            
            # Enhanced result
            result = {
                'success': True,
                'text': transcription,
                'language': getattr(info, 'language', 'unknown'),
                'language_probability': round(getattr(info, 'language_probability', 0), 3),
                'duration': round(getattr(info, 'duration', total_duration), 2),
                'segments_count': segment_count,
                'no_speech_prob': round(getattr(info, 'no_speech_prob', 0), 3),
                'model_info': {
                    'model_size': whisper_config['model_size'],
                    'device': whisper_config['device'],
                    'compute_type': whisper_config['compute_type']
                }
            }
            
            logger.info(f"✅ Transcription: '{transcription[:100]}...' ({segment_count} segments)")
            return result
            
        except Exception as e:
            logger.error(f"❌ Transcription error: {e}")
            return {
                'success': False,
                'error': str(e),
                'error_type': type(e).__name__
            }
        finally:
            # Cleanup temporary file
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    logger.warning(f"Failed to cleanup temp file: {e}")
    
    def process_audio_async(self, audio_data: str) -> Dict[str, Any]:
        """Process audio asynchronously and return result"""
        start_time = time.time()
        try:
            logger.info("🚀 Processing audio transcription")
            
            # Validate and process audio
            audio_bytes = self.validate_audio_data(audio_data)
            
            # Transcribe
            result = self.transcribe_with_whisper(audio_bytes)
            
            # Add timing info
            processing_time = time.time() - start_time
            result['processing_time'] = f"{processing_time:.2f}s"
            result['timestamp'] = time.time()
            
            logger.info(f"✅ Audio processing completed in {processing_time:.2f}s")
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ Audio processing failed after {processing_time:.2f}s: {e}")
            return {
                'success': False,
                'error': str(e),
                'error_type': type(e).__name__,
                'processing_time': f"{processing_time:.2f}s",
                'timestamp': time.time()
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get current model information"""
        whisper_config = self.config.get_whisper_config()
        return {
            'loaded': self.model is not None,
            'load_time': f"{self.model_load_time:.2f}s" if self.model_load_time else None,
            'config': whisper_config
        }
    
    def shutdown(self):
        """Cleanup resources"""
        logger.info("🛑 Shutting down audio processor")
        self.executor.shutdown(wait=True)
        logger.info("✅ Audio processor shutdown complete")