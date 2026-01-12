import cv2
import numpy as np
import time
from datetime import datetime
from logger import logger

class UnifiedCeremonyDisplay:
    
    def __init__(self):
        self.window_name = "Graduation Ceremony"
        self.width = 1920
        self.height = 1080
        self.background_color = (20, 20, 40)  # Dark blue background
        self.primary_color = (255, 215, 0)    # Gold
        self.secondary_color = (255, 255, 255) # White
        self.accent_color = (0, 255, 255)     # Cyan
        self.success_color = (0, 255, 0)      # Green
        
    def _create_gradient_background(self):
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Create gradient from dark blue to black
        for y in range(self.height):
            intensity = int(40 * (1 - y / self.height))
            img[y, :] = [intensity, intensity, intensity + 20]
        
        return img
    
    def _draw_decorative_elements(self, img):
        # Draw golden border
        cv2.rectangle(img, (50, 50), (self.width - 50, self.height - 50), self.primary_color, 8)
        
        # Draw corner decorations
        corner_size = 100
        # Top-left corner
        cv2.line(img, (50, 50), (50 + corner_size, 50), self.primary_color, 6)
        cv2.line(img, (50, 50), (50, 50 + corner_size), self.primary_color, 6)
        
        # Top-right corner
        cv2.line(img, (self.width - 50, 50), (self.width - 50 - corner_size, 50), self.primary_color, 6)
        cv2.line(img, (self.width - 50, 50), (self.width - 50, 50 + corner_size), self.primary_color, 6)
        
        # Bottom-left corner
        cv2.line(img, (50, self.height - 50), (50 + corner_size, self.height - 50), self.primary_color, 6)
        cv2.line(img, (50, self.height - 50), (50, self.height - 50 - corner_size), self.primary_color, 6)
        
        # Bottom-right corner
        cv2.line(img, (self.width - 50, self.height - 50), (self.width - 50 - corner_size, self.height - 50), self.primary_color, 6)
        cv2.line(img, (self.width - 50, self.height - 50), (self.width - 50, self.height - 50 - corner_size), self.primary_color, 6)
        
        # Draw decorative lines
        for i in range(3):
            y = 200 + i * 200
            cv2.line(img, (200, y), (self.width - 200, y), (60, 60, 80), 2)
    
    def _draw_title(self, img, algorithm_name=""):
        # Main title
        title_text = " GRADUATION CEREMONY "
        title_size = cv2.getTextSize(title_text, cv2.FONT_HERSHEY_SIMPLEX, 3.5, 4)[0]
        title_x = (self.width - title_size[0]) // 2
        cv2.putText(img, title_text, (title_x, 180), 
                   cv2.FONT_HERSHEY_SIMPLEX, 3.5, self.primary_color, 4)
        
        # Subtitle with algorithm name
        if algorithm_name:
            subtitle_text = f"Verified by {algorithm_name}"
            subtitle_size = cv2.getTextSize(subtitle_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)[0]
            subtitle_x = (self.width - subtitle_size[0]) // 2
            cv2.putText(img, subtitle_text, (subtitle_x, 220), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, self.accent_color, 2)
    
    def _draw_student_info(self, img, student_info):
        start_y = 320
        line_height = 80
        
        # Student ID
        cv2.putText(img, "Student ID:", (400, start_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.secondary_color, 2)
        cv2.putText(img, str(student_info.get('student_id', 'N/A')), (700, start_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.primary_color, 2)
        
        # Student Name
        cv2.putText(img, "Name:", (400, start_y + line_height), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.secondary_color, 2)
        cv2.putText(img, str(student_info.get('student_name', 'N/A')), (700, start_y + line_height), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.primary_color, 2)
        
        # Course
        cv2.putText(img, "Course:", (400, start_y + line_height * 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.secondary_color, 2)
        cv2.putText(img, str(student_info.get('course', 'N/A')), (700, start_y + line_height * 2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.primary_color, 2)
        
        # Award
        cv2.putText(img, "Award:", (400, start_y + line_height * 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.secondary_color, 2)
        cv2.putText(img, str(student_info.get('studentAward', 'N/A')), (700, start_y + line_height * 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.8, self.primary_color, 2)
    
    def _draw_verification_info(self, img, algorithm_name):
        cv2.putText(img, " VERIFICATION SUCCESSFUL", (400, 750), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, self.success_color, 2)
    
    def _draw_instructions(self, img):
        cv2.putText(img, "Press any key to continue", (400, 950), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, self.secondary_color, 2)
        
        # Add decorative elements around instructions
        cv2.rectangle(img, (350, 920), (self.width - 350, 980), self.primary_color, 3)
    
    def _animate_celebration(self, img, duration=2.0):
        start_time = time.time()
        while time.time() - start_time < duration:
            # Create a copy for animation
            anim_img = img.copy()
            
            # Add sparkle effects
            for _ in range(20):
                x = np.random.randint(100, self.width - 100)
                y = np.random.randint(100, self.height - 100)
                cv2.circle(anim_img, (x, y), 3, self.primary_color, -1)
            
            # Add pulsing effect to title
            pulse = int(50 * np.sin((time.time() - start_time) * 10))
            title_text = "GRADUATION CEREMONY"
            title_size = cv2.getTextSize(title_text, cv2.FONT_HERSHEY_SIMPLEX, 3.5, 4)[0]
            title_x = (self.width - title_size[0]) // 2
            
            # Redraw title with pulse effect
            cv2.putText(anim_img, title_text, (title_x, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 3.5, 
                       (self.primary_color[0] + pulse, self.primary_color[1] + pulse, self.primary_color[2]), 4)
            
            cv2.imshow(self.window_name, anim_img)
            cv2.waitKey(30)
    
    def display_ceremony(self, student_info, algorithm_name="Face Recognition", 
                        show_animation=True, fullscreen=True):
        try:
            # Create window
            if fullscreen:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, self.width, self.height)
            
            # Create the ceremony display
            img = self._create_gradient_background()
            self._draw_decorative_elements(img)
            self._draw_title(img, algorithm_name)
            self._draw_student_info(img, student_info)
            self._draw_verification_info(img, algorithm_name)
            self._draw_instructions(img)
            
            # Show celebration animation if requested
            if show_animation:
                self._animate_celebration(img, duration=2.0)
            
            # Display the final ceremony screen
            cv2.imshow(self.window_name, img)
            
            # Log success message
            logger.success(f"GRADUATION CEREMONY - Student: {student_info.get('student_name', 'Unknown')} (ID: {student_info.get('student_id', 'Unknown')})")
            
            # Wait for user input
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        except Exception as e:
            logger.error(f"Ceremony display failed: {e}")
            # Fallback to simple display
            self._fallback_display(student_info, algorithm_name)
    
    def _fallback_display(self, student_info, algorithm_name):
        try:
            img = np.ones((1080, 1920, 3), dtype=np.uint8) * 50
            cv2.putText(img, "GRADUATION CEREMONY", (400, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 3, (255,255,255), 3)
            cv2.putText(img, f"Student: {student_info.get('student_name', 'Unknown')}", (400, 300), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2)
            cv2.putText(img, f"ID: {student_info.get('student_id', 'Unknown')}", (400, 400), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2)
            cv2.putText(img, "Press any key to continue", (400, 600), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 2)
            
            cv2.imshow("Ceremony Display", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as e:
            logger.error(f"Fallback ceremony display failed: {e}")

# Global instance for easy access
ceremony_display = UnifiedCeremonyDisplay()
