from flask import Flask, render_template, request, jsonify, Response
import logging
import time
import json
import uuid
import os
from threading import Lock
from config import ConfigManager
from audio_processor import AudioProcessor
from llm_processor import LLMProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SpeechToTextApp:
    """Main Speech-to-Text application with modular components"""
    
    def __init__(self):
        # Initialize configuration manager
        self.config = ConfigManager()

        # --- SECURITY: Override sensitive keys with environment variables ---
        # This is the secure way to handle secrets.
        self.config.update('groq', 'api_key', os.getenv('GROQ_API_KEY', self.config.get('groq', 'api_key')))
        self.config.update('server', 'secret_key', os.getenv('SECRET_KEY', self.config.get('server', 'secret_key')))

        self.audio_processor = AudioProcessor(self.config)
        self.llm_processor = LLMProcessor(self.config)
        
        # Results storage with cleanup
        self.results_store = {}
        self.results_lock = Lock()
        
        # Initialize Flask app
        self.app = self._create_flask_app()
        self._register_routes()
        
        logger.info("🚀 Speech-to-Text application initialized")
    
    def _create_flask_app(self) -> Flask:
        """Create and configure Flask application"""
        app = Flask(__name__)
        
        server_config = self.config.get_server_config()
        app.config['SECRET_KEY'] = server_config.get('secret_key')
        app.config['MAX_CONTENT_LENGTH'] = server_config.get('max_content_length')
        
        # CORS headers
        @app.after_request
        def after_request(response):
            response.headers.add('Access-Control-Allow-Origin', '*')
            response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
            response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
            return response
        
        # Error handlers
        @app.errorhandler(413)
        def request_entity_too_large(error):
            return jsonify({
                'success': False,
                'error': 'File too large. Check max content length in config.',
                'max_size': f"{server_config.get('max_content_length', 0) // (1024*1024)}MB"
            }), 413
        
        @app.errorhandler(404)
        def not_found(error):
            return jsonify({
                'success': False,
                'error': 'Endpoint not found',
                'available_endpoints': [
                    '/transcribe', '/chat', '/chat/stream', '/analyze',
                    '/health', '/test_groq', '/config'
                ]
            }), 404
        
        @app.errorhandler(500)
        def internal_error(error):
            logger.error(f"Internal server error: {error}")
            return jsonify({
                'success': False,
                'error': 'Internal server error'
            }), 500
        
        return app
    
    def _register_routes(self):
        """Register all application routes"""
        
        @self.app.route('/')
        def index():
            """Serve the main page"""
            return render_template('index.html')
        
        @self.app.route('/transcribe', methods=['POST'])
        def transcribe():
            """Enhanced transcription endpoint"""
            start_time = time.time()
            
            try:
                data = request.get_json()
                if not data or 'audio' not in data:
                    return jsonify({
                        'success': False,
                        'error': 'No audio data provided'
                    }), 400
                
                audio_data = data['audio']
                logger.info("🎵 Processing transcription request")
                
                # Process audio
                result = self.audio_processor.process_audio_async(audio_data)
                
                if result.get('success'):
                    total_time = time.time() - start_time
                    response_data = {
                        'success': True,
                        'text': result['text'],
                        'language': result.get('language', 'unknown'),
                        'language_probability': result.get('language_probability', 0),
                        'duration': result.get('duration', 0),
                        'segments_count': result.get('segments_count', 0),
                        'no_speech_prob': result.get('no_speech_prob', 0),
                        'processing_time': result.get('processing_time'),
                        'total_time': f"{total_time:.2f}s",
                        'model_info': result.get('model_info', {})
                    }
                    
                    logger.info(f"✅ Transcription completed in {total_time:.2f}s")
                    return jsonify(response_data)
                else:
                    raise Exception(result.get('error', 'Transcription failed'))
                    
            except Exception as e:
                total_time = time.time() - start_time
                logger.error(f"❌ Transcription failed after {total_time:.2f}s: {str(e)}")
                return jsonify({
                    'success': False,
                    'error': str(e),
                    'error_type': type(e).__name__,
                    'total_time': f"{total_time:.2f}s"
                }), 500
        
        @self.app.route('/chat', methods=['POST'])
        def chat():
            """Handle chat requests with LLM"""
            try:
                data = request.get_json()
                message = data.get('message', '')
                context = data.get('context', '')
                
                # Get response from LLM
                llm_response = self.llm_processor.chat_with_context(message, context)
                
                if llm_response['success']:
                    return jsonify({
                        "success": True, 
                        "reply": llm_response['reply']
                    })
                else:
                    raise Exception(llm_response.get('error', 'LLM chat failed'))
                    
            except Exception as e:
                logger.error(f"❌ Chat error: {str(e)}")
                return jsonify({"success": False, "error": str(e)}), 500

        
        @self.app.route('/chat/stream', methods=['POST'])
        def chat_stream():
            """Streaming chat endpoint"""
            try:
                data = request.get_json()
                message = data.get('message', '').strip()
                context = data.get('context', '')
                
                if not message:
                    return jsonify({'success': False, 'error': 'No message provided'}), 400
                
                logger.info(f"💬 Streaming chat request: {message[:50]}...")
                
                def generate():
                    if context:
                        enhanced_message = f"Context: {context}\n\nUser message: {message}"
                        system_prompt = "You are a helpful assistant. Use the provided context to answer the user's question accurately."
                    else:
                        enhanced_message = message
                        system_prompt = None
                    
                    for chunk in self.llm_processor.send_message_stream(enhanced_message, system_prompt):
                        yield f"data: {json.dumps({'content': chunk})}\n\n"
                    
                    yield f"data: {json.dumps({'done': True})}\n\n"
                
                return Response(generate(), mimetype='text/plain')
                
            except Exception as e:
                logger.error(f"❌ Streaming chat error: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/analyze', methods=['POST'])
        def analyze():
            """Analyze transcription with LLM"""
            try:
                data = request.get_json()
                transcription = data.get('transcription', '').strip()
                analysis_type = data.get('type', 'summary')
                
                if not transcription:
                    return jsonify({'success': False, 'error': 'No transcription provided'}), 400
                
                logger.info(f"🔍 Analysis request: {analysis_type} for {len(transcription)} chars")
                
                result = self.llm_processor.analyze_transcription(transcription, analysis_type)
                
                if result['success']:
                    return jsonify(result)
                else:
                    return jsonify(result), 500
                    
            except Exception as e:
                logger.error(f"❌ Analysis error: {e}")
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/test_groq', methods=['GET'])
        def test_groq():
            """Test Groq LLM connectivity"""
            try:
                result = self.llm_processor.test_connection()
                return jsonify(result)
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': str(e)
                }), 500
        
        @self.app.route('/config', methods=['GET', 'POST'])
        def config_endpoint():
            """Configuration management endpoint"""
            if request.method == 'GET':
                # Return current configuration (without sensitive data)
                config_data = {
                    'whisper': self.config.get_whisper_config(),
                    'groq': {
                        **self.config.get_groq_config(),
                        'api_key': '***' if self.config.get('groq', 'api_key') else ''
                    },
                    'audio': self.config.get_audio_config(),
                    'server': self.config.get_server_config()
                }
                return jsonify({
                    'success': True,
                    'config': config_data
                })
            
            elif request.method == 'POST':
                try:
                    data = request.get_json()
                    section = data.get('section')
                    key = data.get('key')
                    value = data.get('value')
                    
                    if not all([section, key, value is not None]):
                        return jsonify({
                            'success': False,
                            'error': 'Missing required fields: section, key, value'
                        }), 400
                    
                    # Update configuration
                    self.config.update(section, key, value)
                    
                    # Reinitialize components if needed
                    if section == 'groq' and key == 'api_key':
                        self.llm_processor._initialize_client()
                    
                    return jsonify({
                        'success': True,
                        'message': f'Configuration updated: {section}.{key}'
                    })
                    
                except Exception as e:
                    return jsonify({
                        'success': False,
                        'error': str(e)
                    }), 500
        
        @self.app.route('/health')
        def health():
            """Enhanced health check endpoint"""
            try:
                whisper_info = self.audio_processor.get_model_info()
                llm_info = self.llm_processor.get_model_info()
                
                return jsonify({
                    'status': 'healthy',
                    'timestamp': time.time(),
                    'components': {
                        'whisper': {
                            'status': 'ready' if whisper_info['loaded'] else 'not_loaded',
                            'model_info': whisper_info
                        },
                        'groq_llm': {
                            'status': 'ready' if llm_info['available'] else 'not_configured',
                            'model_info': llm_info
                        }
                    },
                    'server_info': {
                        'framework': 'Modular Flask Speech-to-Text Server',
                        'features': [
                            'Whisper speech-to-text',
                            'Groq LLM integration',
                            'Streaming chat support',
                            'Transcription analysis',
                            'Modular architecture',
                            'Configuration management'
                        ]
                    },
                    'active_results': len(self.results_store)
                })
            except Exception as e:
                return jsonify({
                    'status': 'error',
                    'error': str(e)
                }), 500
    
    def cleanup_old_results(self):
        """Clean up old results to prevent memory leaks"""
        cleanup_interval = self.config.get('processing', 'cleanup_interval', 300)
        max_cache = self.config.get('processing', 'max_results_cache', 50)
        
        current_time = time.time()
        
        with self.results_lock:
            # Remove expired results
            expired_keys = [
                key for key, value in self.results_store.items()
                if current_time - value.get('timestamp', 0) > cleanup_interval
            ]
            
            # Remove oldest if cache is too large
            if len(self.results_store) > max_cache:
                sorted_keys = sorted(
                    self.results_store.keys(),
                    key=lambda k: self.results_store[k].get('timestamp', 0)
                )
                expired_keys.extend(sorted_keys[:-max_cache])
            
            for key in expired_keys:
                self.results_store.pop(key, None)
            
            if expired_keys:
                logger.info(f"🧹 Cleaned up {len(expired_keys)} old results")
    
    def run(self):
        """Start the Flask application"""
        server_config = self.config.get_server_config()
        
        logger.info("🚀 Starting Enhanced Speech-to-Text Server...")
        logger.info(f"📁 Whisper model: {self.config.get('whisper', 'model_size')}")
        logger.info(f"🤖 Groq LLM: {'✓ Configured' if self.llm_processor.is_available() else '✗ Not configured'}")
        
        # Test connections on startup
        if self.llm_processor.is_available():
            logger.info("🔌 Testing Groq connection...")
            test_result = self.llm_processor.test_connection()
            if test_result['success']:
                logger.info("✅ Groq connection successful!")
            else:
                logger.warning(f"⚠️ Groq connection failed: {test_result['error']}")
        
        logger.info("🎯 Server ready!")
        logger.info(f"🌐 Interface: http://localhost:{server_config.get('port', 5000)}")
        logger.info(f"🧪 Test Groq: http://localhost:{server_config.get('port', 5000)}/test_groq")
        logger.info(f"⚙️ Config: http://localhost:{server_config.get('port', 5000)}/config")
        
        self.app.run(
            debug=server_config.get('debug', False),
            host=server_config.get('host', '0.0.0.0'),
            port=server_config.get('port', 5000),
            threaded=True
        )
    
    def shutdown(self):
        """Clean shutdown of all components"""
        logger.info("🛑 Shutting down Speech-to-Text application")
        self.audio_processor.shutdown()
        logger.info("✅ Application shutdown complete")


# Main execution
if __name__ == '__main__':
    try:
        app = SpeechToTextApp()
        app.run()
    except KeyboardInterrupt:
        logger.info("🛑 Server stopped by user")
    except Exception as e:
        logger.error(f"❌ Server failed to start: {e}")
    finally:
        try:
            app.shutdown()
        except:
            pass