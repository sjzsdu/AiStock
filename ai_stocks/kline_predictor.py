from ai_stocks.predictions import KlinePrediction
from .base_stocks import BaseStocks


class KlinePredictor(BaseStocks):
    def create_prediction_instance(self, symbol, **kwargs):
        return KlinePrediction(symbol, **kwargs)
