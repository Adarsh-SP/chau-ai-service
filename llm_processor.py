import logging
import time
import re
from typing import Dict, Any, Iterator, Optional
from groq import Groq

logger = logging.getLogger(__name__)

class LLMProcessor:
    """Enhanced Groq LLM integration with streaming support"""
    
    def __init__(self, config_manager):
        self.config = config_manager
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Groq client"""
        try:
            if not self.config.validate_groq_config():
                logger.warning("⚠️ Groq not configured - LLM features disabled")
                return
            
            api_key = self.config.get('groq', 'api_key')
            self.client = Groq(api_key=api_key)
            logger.info("✅ Groq client initialized")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Groq client: {e}")
            self.client = None
    
    def is_available(self) -> bool:
        """Check if LLM is available"""
        return self.client is not None
    
    def clean_response(self, text: str) -> str:
        """Clean markdown formatting from AI responses"""
        # Remove markdown headers
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        
        # Remove bold/italic markdown
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        
        # Remove bullet points and list formatting
        text = re.sub(r'^[-•*]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        
        # Clean up multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove code blocks
        text = re.sub(r'``````', '', text, flags=re.DOTALL)
        text = re.sub(r'`([^`]+)`', r'\1', text)
        
        # Remove underscores and other markdown
        text = re.sub(r'_{1,2}(.*?)_{1,2}', r'\1', text)
        
        return text.strip()
    
    def send_message(self, message: str, system_prompt: Optional[str] = None, stream: bool = False) -> Dict[str, Any]:
        """Send message to Groq LLM"""
        if not self.is_available():
            return {
                'success': False,
                'error': 'Groq client not initialized. Check API key configuration.'
            }
        
        try:
            start_time = time.time()
            groq_config = self.config.get_groq_config()
            
            logger.info(f"🤖 Sending to Groq: {message[:50]}...")
            
            # Prepare messages
            messages = []
            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt
                })
            else:
                messages.append({
                    "role": "system",
                    "content": """You are a helpful, conversational AI assistant. 
                    Respond naturally like you're having a conversation with a friend.
                    
                    Guidelines:
                    - Give clear, direct answers
                    - Use simple, conversational language
                    - Don't use markdown formatting (**, ##, ###, -, etc.)
                    - Don't create structured lists unless specifically asked
                    - Speak naturally as if talking out loud
                    - Keep responses concise but informative
                    - Use regular paragraphs separated by line breaks
                    - Sound friendly and approachable"""
                })
            
            messages.append({
                "role": "user",
                "content": message
            })
            
            # Prepare request parameters
            request_params = {
                "model": groq_config.get('model', 'llama-3.1-8b-instant'),
                "messages": messages,
                "max_tokens": groq_config.get('max_completion_tokens', 8192),
                "temperature": groq_config.get('temperature', 1.0),
                "top_p": groq_config.get('top_p', 1.0),
                "stream": stream,
                "stop": None
            }
            
            # Remove reasoning_effort if not supported by the model
            if groq_config.get('reasoning_effort'):
                request_params['reasoning_effort'] = groq_config.get('reasoning_effort', 'medium')
            
            # Make request
            completion = self.client.chat.completions.create(**request_params)
            
            if stream:
                return {
                    'success': True,
                    'stream': completion,
                    'model': groq_config.get('model'),
                    'request_time': time.time() - start_time
                }
            else:
                # Non-streaming response
                reply = completion.choices[0].message.content
                processing_time = time.time() - start_time
                
                # Clean the response from markdown formatting
                cleaned_reply = self.clean_response(reply)
                
                # Only include JSON-serializable data
                usage_info = None
                if hasattr(completion, 'usage') and completion.usage:
                    usage_info = {
                        'prompt_tokens': getattr(completion.usage, 'prompt_tokens', 0),
                        'completion_tokens': getattr(completion.usage, 'completion_tokens', 0),
                        'total_tokens': getattr(completion.usage, 'total_tokens', 0)
                    }
                
                result = {
                    'success': True,
                    'reply': cleaned_reply.strip(),
                    'model': groq_config.get('model'),
                    'usage': usage_info,
                    'processing_time': f"{processing_time:.2f}s",
                    'timestamp': time.time()
                }
                
                logger.info(f"✅ Groq replied in {processing_time:.2f}s: {cleaned_reply[:50]}...")
                return result
                
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"❌ Groq error after {processing_time:.2f}s: {e}")
            return {
                'success': False,
                'error': str(e),
                'error_type': type(e).__name__,
                'processing_time': f"{processing_time:.2f}s"
            }
    
    def send_message_stream(self, message: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        """Send message to Groq LLM with streaming response"""
        result = self.send_message(message, system_prompt, stream=True)
        
        if not result['success']:
            yield f"Error: {result['error']}"
            return
        
        try:
            for chunk in result['stream']:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"❌ Streaming error: {e}")
            yield f"\n\nError during streaming: {e}"
    
    def test_connection(self) -> Dict[str, Any]:
        """Test Groq connection"""
        if not self.is_available():
            return {
                'success': False,
                'error': 'Groq client not available'
            }
        
        try:
            test_message = "Hello! Please respond with exactly: 'Groq connection test successful'"
            result = self.send_message(test_message)
            
            if result['success']:
                return {
                    'success': True,
                    'message': 'Groq connection test passed',
                    'model': result.get('model'),
                    'response': result.get('reply', '')[:100] + '...' if len(result.get('reply', '')) > 100 else result.get('reply', ''),
                    'processing_time': result.get('processing_time')
                }
            else:
                return {
                    'success': False,
                    'error': f"Test failed: {result.get('error')}"
                }
        except Exception as e:
            return {
                'success': False,
                'error': f"Connection test failed: {str(e)}"
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get current model information"""
        groq_config = self.config.get_groq_config()
        return {
            'available': self.is_available(),
            'model': groq_config.get('model'),
            'config': {
                'max_completion_tokens': groq_config.get('max_completion_tokens'),
                'temperature': groq_config.get('temperature'),
                'top_p': groq_config.get('top_p'),
                'reasoning_effort': groq_config.get('reasoning_effort'),
                'stream_enabled': groq_config.get('stream', True)
            },
            'api_key_configured': bool(groq_config.get('api_key'))
        }
    
    def update_api_key(self, api_key: str) -> bool:
        """Update Groq API key"""
        try:
            self.config.update('groq', 'api_key', api_key)
            self._initialize_client()
            return self.is_available()
        except Exception as e:
            logger.error(f"❌ Failed to update API key: {e}")
            return False
    
    def chat_with_context(self, message: str, context: str = None, stream: bool = False) -> Dict[str, Any]:
        """Chat with additional context (like transcription)"""
        if context:
            enhanced_message = f"Context: {context}\n\nUser message: {message}"
            system_prompt = """You are a voice AI assistant. Respond as if you're speaking out loud.
            
            - Use natural, spoken language
            - No markdown, bullet points, or formatting
            - Keep responses conversational
            - Speak in complete sentences
            - Be concise but informative
            - Sound friendly and helpful
            - Use the provided context to answer accurately"""
        else:
            enhanced_message = message
            system_prompt = """You are a voice AI assistant. Respond naturally as if speaking.
            
            - Talk like you're having a conversation
            - No formatting or structured text
            - Keep it simple and clear
            - Be friendly and direct
            - Sound natural and conversational"""
        
        return self.send_message(enhanced_message, system_prompt, stream)
    
    def analyze_transcription(self, transcription: str, analysis_type: str = "summary") -> Dict[str, Any]:
        """Analyze transcription with specific analysis type"""
        analysis_prompts = {
            "summary": f"Please provide a conversational summary of this transcription: {transcription}",
            "key_points": f"Tell me the key points from this transcription in a natural way: {transcription}",
            "action_items": f"What action items or tasks can you identify from this transcription? Explain naturally: {transcription}",
            "sentiment": f"How would you describe the sentiment and tone of this transcription? Speak naturally: {transcription}",
            "topics": f"What are the main topics discussed in this transcription? Explain conversationally: {transcription}"
        }
        
        prompt = analysis_prompts.get(analysis_type, analysis_prompts["summary"])
        system_prompt = """You are a voice assistant analyzing spoken content. 
        
        - Respond conversationally as if speaking
        - No markdown formatting or structured lists
        - Use natural language
        - Be clear and helpful
        - Sound like you're explaining to a friend"""
        
        return self.send_message(prompt, system_prompt)
    
    # Convenience methods that return just the text content
    def chat(self, message: str, context: str = None) -> str:
        """Simple chat method that returns just the reply text"""
        result = self.chat_with_context(message, context)
        return result.get('reply', '') if result.get('success') else f"Error: {result.get('error', 'Unknown error')}"
    
    def analyze(self, transcription: str, analysis_type: str = "summary") -> str:
        """Simple analyze method that returns just the analysis text"""
        result = self.analyze_transcription(transcription, analysis_type)
        return result.get('reply', '') if result.get('success') else f"Error: {result.get('error', 'Unknown error')}"
