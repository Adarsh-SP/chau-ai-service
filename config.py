import json
import os
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ConfigManager:
    """Enhanced configuration manager with validation"""
    
    def __init__(self, config_file: str = 'config.json'):
        self.config_file = config_file
        self.config = self._load_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Default configuration template"""
        return {
            'whisper': {
                'model_size': 'base',
                'model_directory': None,
                'device': 'auto',
                'compute_type': 'auto',
                'language': 'en'
            },
            'groq': {
                'api_key': '', 
                'model': 'openai/gpt-oss-20b',
                'max_completion_tokens': 8192,
                'temperature': 1.0,
                'top_p': 1.0,
                'reasoning_effort': 'medium',
                'timeout': 30,
                'stream': True
            },
            'audio': {
                'max_duration': 300,  # 5 minutes max
                'sample_rate': 16000,
                'chunk_size': 1024,
                'max_file_size': 50 * 1024 * 1024  # 50MB
            },
            'server': {
                'host': '0.0.0.0',
                'port': 5000,
                'debug': False,
                'max_content_length': 100 * 1024 * 1024,  # 100MB
                'secret_key': 'your-secret-key-change-this'
            },
            'processing': {
                'max_workers': 8,
                'cleanup_interval': 300,  # 5 minutes
                'task_timeout': 60,
                'max_results_cache': 50
            }
        }
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration with validation and defaults"""
        default_config = self._get_default_config()
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    file_config = json.load(f)
                    config = self._merge_configs(default_config, file_config)
                    logger.info(f"✅ Configuration loaded from {self.config_file}")
                    return config
            except Exception as e:
                logger.warning(f"⚠️ Error reading config file: {e}, using defaults")
        
        # Create default config file
        self._save_config(default_config)
        logger.info(f"📝 Created default configuration: {self.config_file}")
        return default_config
    
    def _merge_configs(self, default: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge configurations"""
        result = default.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = value
        return result
    
    def _save_config(self, config: Dict[str, Any]):
        """Save configuration to file"""
        try:
            with open(self.config_file, 'w') as f:
                json.dump(config, f, indent=2)
            logger.info(f"💾 Configuration saved to {self.config_file}")
        except Exception as e:
            logger.warning(f"Could not save config file: {e}")
    
    def get(self, section: str, key: str = None, default=None):
        """Get configuration value"""
        if key is None:
            return self.config.get(section, default)
        return self.config.get(section, {}).get(key, default)
    
    def update(self, section: str, key: str, value):
        """Update configuration value"""
        if section not in self.config:
            self.config[section] = {}
        self.config[section][key] = value
        self._save_config(self.config)
    
    def validate_groq_config(self) -> bool:
        """Validate Groq configuration"""
        api_key = self.get('groq', 'api_key')
        if not api_key or api_key == '':
            logger.warning("⚠️ Groq API key not configured")
            return False
        return True
    
    def get_groq_config(self) -> Dict[str, Any]:
        """Get Groq configuration"""
        return self.get('groq', default={})
    
    def get_whisper_config(self) -> Dict[str, Any]:
        """Get Whisper configuration"""
        return self.get('whisper', default={})
    
    def get_audio_config(self) -> Dict[str, Any]:
        """Get audio processing configuration"""
        return self.get('audio', default={})
    
    def get_server_config(self) -> Dict[str, Any]:
        """Get server configuration"""
        return self.get('server', default={})