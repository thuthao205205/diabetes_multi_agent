from app import get_history_db
from ui.history_interface import render_history_interface

render_history_interface(get_history_db())
