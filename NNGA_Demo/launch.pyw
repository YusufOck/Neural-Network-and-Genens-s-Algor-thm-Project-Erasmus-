"""Console-free Windows entrypoint; startup errors remain visible and logged."""
from pathlib import Path
import runpy
import sys
import traceback

base=Path(__file__).resolve().parent
(base/'output').mkdir(exist_ok=True)
previous_stdout,previous_stderr=sys.stdout,sys.stderr
with (base/'output/window.log').open('a',encoding='utf-8',buffering=1) as log:
    sys.stdout=sys.stderr=log
    try:
        runpy.run_path(str(base/'demo.py'),run_name='__main__')
    except Exception:
        traceback.print_exc()
        import tkinter as tk
        from tkinter import messagebox
        root=tk.Tk();root.withdraw()
        messagebox.showerror('NNGA Demo',f'Could not start the demo. Details:\n{base / "output/window.log"}',parent=root)
        root.destroy()
    finally:
        sys.stdout,sys.stderr=previous_stdout,previous_stderr
