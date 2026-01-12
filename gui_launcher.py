import threading
import subprocess
import importlib.util
import tkinter as tk
from tkinter import ttk, messagebox
from logger import logger


class StatusConsole(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.text = tk.Text(self, height=14, wrap='word', state='disabled')
        self.scroll = ttk.Scrollbar(self, command=self.text.yview)
        self.text.configure(yscrollcommand=self.scroll.set)
        self.text.grid(row=0, column=0, sticky='nsew')
        self.scroll.grid(row=0, column=1, sticky='ns')
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

    def append(self, msg):
        self.text.configure(state='normal')
        self.text.insert('end', msg + "\n")
        self.text.see('end')
        self.text.configure(state='disabled')


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Face Recognition - Launcher')
        self.geometry('760x520')
        self.minsize(680, 480)
        
        # Set up logger callback
        logger.set_gui_callback(self._status_cb)

        header = ttk.Label(self, text='Face Recognition System', font=('Segoe UI', 16, 'bold'))
        header.pack(pady=10)

        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=8)

        self._make_button(btn_frame, 'Add Student', self.open_add_student_dialog, 0, 0)
        self._make_button(btn_frame, 'Manage Student', self.manage_student_dialog, 0, 1)
        self._make_button(btn_frame, 'View Students', self.view_students_dialog, 0, 2)
        # Only keep 3 separate algorithm buttons
        self._make_button(btn_frame, 'Start Haar Recognition', self.start_haar_recognition, 1, 0)
        self._make_button(btn_frame, 'Start CNN Recognition', self.start_cnn_recognition, 1, 1)
        self._make_button(btn_frame, 'Start FaceNet Recognition', self.start_facenet_recognition, 1, 2)
        # Manage student handles CRUD (edit, delete, generate QR)
        # Removed standalone dataset management buttons per request

        sep = ttk.Separator(self, orient='horizontal')
        sep.pack(fill='x', pady=8)

        self.console = StatusConsole(self)
        self.console.pack(fill='both', expand=True, padx=10, pady=6)

    def _make_button(self, parent, text, cmd, r, c):
        btn = ttk.Button(parent, text=text, command=cmd, width=28)
        btn.grid(row=r, column=c, padx=6, pady=6, sticky='ew')

    def _run_threaded(self, target, *args, **kwargs):
        t = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
        t.start()

    def _status_cb(self, message, status_type='info'):
        prefix = {
            'success': '✅',
            'warning': '⚠️',
            'error': '❌',
            'info': 'ℹ️'
        }.get(status_type, '•')
        self.console.append(f"{prefix} {message}")

    def open_add_student_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title('Add Student')
        dlg.transient(self)
        dlg.grab_set()

        frm = ttk.Frame(dlg, padding=12)
        frm.pack(fill='both', expand=True)

        ttk.Label(frm, text='Student ID').grid(row=0, column=0, sticky='w', pady=4)
        entry_id = ttk.Entry(frm, width=28)
        entry_id.grid(row=0, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Student Name').grid(row=1, column=0, sticky='w', pady=4)
        entry_name = ttk.Entry(frm, width=28)
        entry_name.grid(row=1, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Course').grid(row=2, column=0, sticky='w', pady=4)
        entry_course = ttk.Entry(frm, width=28)
        entry_course.grid(row=2, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Award').grid(row=3, column=0, sticky='w', pady=4)
        entry_award = ttk.Entry(frm, width=28)
        entry_award.grid(row=3, column=1, sticky='ew', pady=4)

        btns = ttk.Frame(frm)
        btns.grid(row=4, column=0, columnspan=2, pady=8)

        def on_submit():
            sid = entry_id.get().strip()
            name = entry_name.get().strip()
            course = entry_course.get().strip()
            award = entry_award.get().strip()
            if not sid or not name or not course or not award:
                messagebox.showerror('Missing info', 'Please fill all fields')
                return
            dlg.destroy()
            self._run_threaded(self._add_student_flow, sid, name, course, award)

        ttk.Button(btns, text='Start', command=on_submit).grid(row=0, column=0, padx=6)
        ttk.Button(btns, text='Cancel', command=dlg.destroy).grid(row=0, column=1, padx=6)

        frm.grid_columnconfigure(1, weight=1)

    def _add_student_flow(self, student_id, student_name, course, award):
        self._status_cb(f"Starting capture for {student_name} ({student_id})", 'info')
        try:
            spec = importlib.util.spec_from_file_location('capture_dataset', 'capture_dataset.py')
            cap_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cap_mod)
            total = cap_mod.capture_dataset(student_id, student_name, course, award, status_callback=self._status_cb)
            if not total or total <= 0:
                self._status_cb('Capture finished with no samples', 'warning')
                return
            self._status_cb(f'Capture completed. {total} samples saved.', 'success')
        except Exception as e:
            self._status_cb(f'Capture failed: {e}', 'error')
            return

        try:
            self._status_cb('Generating QR codes...', 'info')
            spec = importlib.util.spec_from_file_location('generate_qr', 'generate_qr.py')
            qr_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(qr_mod)
            ok = False
            if hasattr(qr_mod, 'generate_qr_codes_for_student'):
                ok = qr_mod.generate_qr_codes_for_student(student_id, student_name, course, award, status_callback=self._status_cb)
            else:
                ok = qr_mod.generate_qr_codes(status_callback=self._status_cb)
            if ok:
                self._status_cb('QR generation completed', 'success')
            else:
                self._status_cb('QR generation completed with issues', 'warning')
        except Exception as e:
            self._status_cb(f'QR generation failed: {e}', 'error')

    # Ceremony and multi-recognition buttons removed per request

    def _maybe_train_cnn(self):
        try:
            logger.info('Training CNN model (auto)...', show_in_gui=True)
            spec = importlib.util.spec_from_file_location('train_cnn_model', 'train_cnn_model.py')
            cnn_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cnn_mod)
            ok = cnn_mod.train_cnn_model(status_callback=self._status_cb)
            if ok:
                logger.success('CNN training completed', show_in_gui=True)
            else:
                logger.warning('CNN training reported issues', show_in_gui=True)
        except Exception as e:
            logger.error(f'Auto-train CNN failed: {e}', show_in_gui=True)


    def _maybe_train_haar(self):
        try:
            logger.info('Training Haar model (auto)...', show_in_gui=True)
            spec = importlib.util.spec_from_file_location('train_lbph_model', 'train_lbph_model.py')
            lbph_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lbph_mod)
            ok = lbph_mod.train_lbph(status_callback=self._status_cb)
            if ok:
                logger.success('Haar training completed', show_in_gui=True)
            else:
                logger.warning('Haar training reported issues', show_in_gui=True)
        except Exception as e:
            logger.error(f'Auto-train Haar failed: {e}', show_in_gui=True)

    def start_haar_recognition(self):
        def run():
            try:
                logger.info('Preparing Haar (auto-train)...', show_in_gui=True)
                self._maybe_train_haar()
                logger.info('Starting Haar recognition...', show_in_gui=True)
                if self._file_exists('haar_face_recognition.py'):
                    subprocess.Popen(['python', 'haar_face_recognition.py'])
                    logger.success('Haar recognition started. Close the window to stop.', show_in_gui=True)
                else:
                    raise FileNotFoundError('haar_face_recognition.py not found')
            except Exception as e:
                logger.error(f'Failed to start Haar recognition: {e}', show_in_gui=True)
        self._run_threaded(run)

    def start_facenet_recognition(self):
        def run():
            try:
                logger.info('Starting FaceNet recognition (builds database on startup)...', show_in_gui=True)
                if self._file_exists('facenet_recognition.py'):
                    subprocess.Popen(['python', 'facenet_recognition.py'])
                    logger.success('FaceNet recognition started. Close the window to stop.', show_in_gui=True)
                else:
                    raise FileNotFoundError('facenet_recognition.py not found')
            except Exception as e:
                logger.error(f'Failed to start FaceNet recognition: {e}', show_in_gui=True)
        self._run_threaded(run)

    def start_cnn_recognition(self):
        def run():
            try:
                logger.info('Preparing CNN (auto-train)...', show_in_gui=True)
                self._maybe_train_cnn()
                logger.info('Starting CNN recognition...', show_in_gui=True)
                if self._file_exists('cnn_face_recognition.py'):
                    subprocess.Popen(['python', 'cnn_face_recognition.py'])
                    logger.success('CNN recognition started. Close the window to stop.', show_in_gui=True)
                else:
                    raise FileNotFoundError('cnn_face_recognition.py not found')
            except Exception as e:
                logger.error(f'Failed to start CNN recognition: {e}', show_in_gui=True)
        self._run_threaded(run)


    def generate_qr(self):
        self._run_threaded(self._generate_qr_bg)

    def _generate_qr_bg(self):
        try:
            self._status_cb('Generating QR codes...', 'info')
            spec = importlib.util.spec_from_file_location('generate_qr', 'generate_qr.py')
            qr_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(qr_mod)
            ok = qr_mod.generate_qr_codes(status_callback=self._status_cb)
            if ok:
                self._status_cb('QR generation completed', 'success')
            else:
                self._status_cb('QR generation completed with issues', 'warning')
        except Exception as e:
            self._status_cb(f'QR generation failed: {e}', 'error')
    
    def generate_qr_one(self, student_id):
        def run():
            try:
                self._status_cb(f'Generating QR for {student_id}...', 'info')
                spec = importlib.util.spec_from_file_location('generate_qr', 'generate_qr.py')
                qr_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(qr_mod)
                ok = False
                if hasattr(qr_mod, 'generate_qr_codes_for_student'):
                    ok = qr_mod.generate_qr_codes_for_student(student_id, status_callback=self._status_cb)
                else:
                    ok = False
                if ok:
                    self._status_cb(f'QR created: qrcodes/{student_id}.png', 'success')
                else:
                    self._status_cb('QR generation helper not available, use Generate All QR Codes.', 'warning')
            except Exception as e:
                self._status_cb(f'QR (single) failed: {e}', 'error')
        self._run_threaded(run)

    # Manage Student dialog (CRUD: edit CSV fields, delete student, generate QR)
    def manage_student_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title('Manage Student')
        dlg.transient(self)
        dlg.grab_set()
        frm = ttk.Frame(dlg, padding=12)
        frm.pack(fill='both', expand=True)

        # Fields
        ttk.Label(frm, text='Student ID').grid(row=0, column=0, sticky='w', pady=4)
        entry_id = ttk.Entry(frm, width=28)
        entry_id.grid(row=0, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Name').grid(row=1, column=0, sticky='w', pady=4)
        entry_name = ttk.Entry(frm, width=28)
        entry_name.grid(row=1, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Course').grid(row=2, column=0, sticky='w', pady=4)
        entry_course = ttk.Entry(frm, width=28)
        entry_course.grid(row=2, column=1, sticky='ew', pady=4)

        ttk.Label(frm, text='Award').grid(row=3, column=0, sticky='w', pady=4)
        entry_award = ttk.Entry(frm, width=28)
        entry_award.grid(row=3, column=1, sticky='ew', pady=4)

        frm.grid_columnconfigure(1, weight=1)

        # Load existing data by typing ID
        def load_student():
            sid = entry_id.get().strip()
            if not sid:
                entry_name.delete(0, 'end')
                entry_course.delete(0, 'end')
                entry_award.delete(0, 'end')
                return
            try:
                import pandas as pd, os
                if os.path.exists('students.csv'):
                    df = pd.read_csv('students.csv')
                    row = df[df['student_id'] == sid]
                    if not row.empty:
                        entry_name.delete(0, 'end'); entry_name.insert(0, str(row.iloc[0].get('student_name', '')))
                        entry_course.delete(0, 'end'); entry_course.insert(0, str(row.iloc[0].get('course', '')))
                        entry_award.delete(0, 'end'); entry_award.insert(0, str(row.iloc[0].get('studentAward', '')))
                    else:
                        # Clear fields for new
                        entry_name.delete(0, 'end')
                        entry_course.delete(0, 'end')
                        entry_award.delete(0, 'end')
                else:
                    self._status_cb('students.csv not found', 'warning')
            except Exception as e:
                self._status_cb(f'Error reading CSV: {e}', 'error')

        entry_id.bind('<KeyRelease>', lambda e: load_student())

        # Actions
        btns = ttk.Frame(frm)
        btns.grid(row=4, column=0, columnspan=2, pady=8)

        def save_changes():
            new_id = entry_id.get().strip()
            name = entry_name.get().strip()
            course = entry_course.get().strip()
            award = entry_award.get().strip()
            if not new_id or not name:
                messagebox.showerror('Missing', 'Student ID and Name are required')
                return
            try:
                import pandas as pd, os, glob, shutil
                df = pd.read_csv('students.csv') if os.path.exists('students.csv') else pd.DataFrame(columns=['student_id','student_name','course','studentAward','face_id'])
                # Detect if updating existing student (by matching current ID in df)
                exists = (df['student_id'] == new_id).any()
                if exists:
                    df.loc[df['student_id'] == new_id, ['student_name','course','studentAward']] = [name, course, award]
                else:
                    # If changing from an old ID to new ID, try to find a row by name or keep as new
                    # Here we add as new with next face_id
                    next_face_id = 1
                    if 'face_id' in df.columns and df['face_id'].notna().any():
                        try:
                            next_face_id = int(pd.to_numeric(df['face_id'], errors='coerce').max()) + 1
                        except Exception:
                            next_face_id = 1
                    df = pd.concat([df, pd.DataFrame([{
                        'student_id': new_id,
                        'student_name': name,
                        'course': course,
                        'studentAward': award,
                        'face_id': next_face_id
                    }])], ignore_index=True)
                df.to_csv('students.csv', index=False)
                self._status_cb(f'Student {new_id} saved to CSV', 'success')
            except Exception as e:
                self._status_cb(f'Failed to save: {e}', 'error')

        def delete_student():
            sid = entry_id.get().strip()
            if not sid:
                messagebox.showerror('Missing', 'Enter Student ID')
                return
            if not messagebox.askyesno('Confirm Delete', f'Delete student {sid} from CSV and all dataset photos?'):
                return
            try:
                import pandas as pd, os, glob
                # Remove from CSV
                if os.path.exists('students.csv'):
                    df = pd.read_csv('students.csv')
                    df = df[df['student_id'] != sid]
                    df.to_csv('students.csv', index=False)
                # Delete dataset images
                deleted = 0
                for p in glob.glob(os.path.join('dataset', f'User.{sid}.*.jpg')):
                    try:
                        os.remove(p); deleted += 1
                    except Exception:
                        pass
                # Delete portrait photo and QR
                try:
                    os.remove(os.path.join('photos', f'{sid}.png'))
                except Exception:
                    pass
                try:
                    os.remove(os.path.join('qrcodes', f'{sid}.png'))
                except Exception:
                    pass
                self._status_cb(f'Deleted {sid} (and {deleted} dataset images)', 'success')
            except Exception as e:
                self._status_cb(f'Delete failed: {e}', 'error')

        def generate_qr_btn():
            sid = entry_id.get().strip()
            if not sid:
                messagebox.showerror('Missing', 'Enter Student ID')
                return
            self.generate_qr_one(sid)

        ttk.Button(btns, text='Save Changes', command=save_changes).grid(row=0, column=0, padx=6, pady=4)
        ttk.Button(btns, text='Delete Student', command=delete_student).grid(row=0, column=1, padx=6, pady=4)
        ttk.Button(btns, text='Generate QR', command=generate_qr_btn).grid(row=1, column=0, padx=6, pady=4)

    def view_students_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title('Students')
        dlg.geometry('720x420')
        dlg.transient(self)
        dlg.grab_set()

        top = ttk.Frame(dlg, padding=8)
        top.pack(fill='both', expand=True)

        cols = ('student_id', 'student_name', 'course', 'studentAward', 'face_id')
        tree = ttk.Treeview(top, columns=cols, show='headings')
        for c, text in zip(cols, ['ID', 'Name', 'Course', 'Award', 'Face ID']):
            tree.heading(c, text=text)
            tree.column(c, width=120 if c!='student_name' else 180, anchor='w')
        vs = ttk.Scrollbar(top, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=vs.set)
        tree.grid(row=0, column=0, sticky='nsew')
        vs.grid(row=0, column=1, sticky='ns')

        btns = ttk.Frame(top)
        btns.grid(row=1, column=0, columnspan=2, sticky='ew', pady=6)
        def refresh():
            for r in tree.get_children():
                tree.delete(r)
            try:
                import pandas as pd, os
                if os.path.exists('students.csv'):
                    df = pd.read_csv('students.csv')
                    for _, row in df.iterrows():
                        tree.insert('', 'end', values=(
                            row.get('student_id', ''),
                            row.get('student_name', ''),
                            row.get('course', ''),
                            row.get('studentAward', ''),
                            row.get('face_id', '')
                        ))
                else:
                    self._status_cb('students.csv not found', 'warning')
            except Exception as e:
                self._status_cb(f'Failed to load students: {e}', 'error')
        ttk.Button(btns, text='Refresh', command=refresh).pack(side='left')
        ttk.Button(btns, text='Close', command=dlg.destroy).pack(side='right')

        top.grid_rowconfigure(0, weight=1)
        top.grid_columnconfigure(0, weight=1)
        refresh()

    @staticmethod
    def _file_exists(path):
        import os
        return os.path.exists(path)


if __name__ == '__main__':
    app = App()
    app.mainloop()


