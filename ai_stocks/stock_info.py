from ai_stocks.predictions import predictions_list


class StockInfo:
    """单只股票的预测入口，默认挂载 stock 预测器。"""

    def __init__(self, symbol, predicts=None, **kwargs):
        self.symbol = symbol
        self.predicts = {}
        names = ["stock"] if predicts is None else predicts
        for item in names:
            predictor_cls = self.get_predict(item) if isinstance(item, str) else item
            if predictor_cls is None:
                raise ValueError(f"unknown predictor: {item}")
            predict_kwargs = kwargs.get(predictor_cls.name, {})
            self.predicts[predictor_cls.name] = predictor_cls(symbol, **predict_kwargs)

    @staticmethod
    def get_predict(name: str):
        for predict in predictions_list:
            if predict.name == name:
                return predict
        return None

    def train(self, **kwargs):
        return {name: predictor.train(**kwargs) for name, predictor in self.predicts.items()}

    def predict_next_day(self):
        if "stock" not in self.predicts:
            raise ValueError("predict_next_day requires the 'stock' predictor")
        result = self.predicts["stock"].predict()
        return float(result.predicts[0])

    def __getattr__(self, key: str):
        if key in self.predicts:
            return self.predicts[key]
        raise AttributeError(f"'StockInfo' object has no attribute '{key}'")
