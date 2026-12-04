from app import get_coordinator, get_history_db
from ui.prediction_interface import render_prediction_interface

render_prediction_interface(get_coordinator(), get_history_db())
