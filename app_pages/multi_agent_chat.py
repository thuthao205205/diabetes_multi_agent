from app import get_coordinator, get_history_db
from ui.chat_interface import render_chat_interface

render_chat_interface(get_coordinator(), get_history_db())
