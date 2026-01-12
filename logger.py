import sys
import os
from datetime import datetime

class FaceRecognitionLogger:
    
    def __init__(self):
        self.gui_callback = None
        self.terminal_output = True
    
    def set_gui_callback(self, callback):
        self.gui_callback = callback
    
    def set_terminal_output(self, enabled):
        self.terminal_output = enabled
    
    def _format_message(self, message, level):
        timestamp = datetime.now().strftime("%H:%M:%S")
        return f"[{timestamp}] [{level}] {message}"
    
    def _print_terminal(self, message, level):
        if not self.terminal_output:
            return
            
        colors = {
            'SUCCESS': '\033[92m',  # Green
            'ERROR': '\033[91m',    # Red
            'WARNING': '\033[93m',  # Yellow
            'INFO': '\033[94m',     # Blue
            'RESET': '\033[0m'      # Reset
        }
        
        color = colors.get(level, colors['RESET'])
        reset = colors['RESET']
        
        if level == 'SUCCESS':
            print(f"{color}✅ {message}{reset}")
        elif level == 'ERROR':
            print(f"{color}❌ {message}{reset}")
        elif level == 'WARNING':
            print(f"{color}⚠️  {message}{reset}")
        elif level == 'INFO':
            print(f"{color}ℹ️  {message}{reset}")
        else:
            print(f"{color}{message}{reset}")
    
    def success(self, message, show_in_gui=True):
        formatted_msg = self._format_message(message, 'SUCCESS')
        
        if show_in_gui and self.gui_callback:
            self.gui_callback(message, 'success')
        
        self._print_terminal(formatted_msg, 'SUCCESS')
    
    def error(self, message, show_in_gui=False):
        formatted_msg = self._format_message(message, 'ERROR')
        
        if show_in_gui and self.gui_callback:
            self.gui_callback(message, 'error')
        
        self._print_terminal(formatted_msg, 'ERROR')
    
    def warning(self, message, show_in_gui=False):
        formatted_msg = self._format_message(message, 'WARNING')
        
        if show_in_gui and self.gui_callback:
            self.gui_callback(message, 'warning')
        
        self._print_terminal(formatted_msg, 'WARNING')
    
    def info(self, message, show_in_gui=False):
        formatted_msg = self._format_message(message, 'INFO')
        
        if show_in_gui and self.gui_callback:
            self.gui_callback(message, 'info')
        
        self._print_terminal(formatted_msg, 'INFO')

# Global logger instance
logger = FaceRecognitionLogger()
