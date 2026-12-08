from __future__ import annotations

# BigAlpha e2e bars: 3-level order book, integer prices, instrument_id.
ID_COLS = ["date", "instrument_id"]
PRICE_BASE_COLS = ["open", "high", "low", "close"]
ASK_PRICE_COLS = [f"ask_price{i}" for i in range(1, 4)]
BID_PRICE_COLS = [f"bid_price{i}" for i in range(1, 4)]
ASK_VOLUME_COLS = [f"ask_volume{i}" for i in range(1, 4)]
BID_VOLUME_COLS = [f"bid_volume{i}" for i in range(1, 4)]
ASK_ORDER_COLS = [f"ask_num_orders{i}" for i in range(1, 4)]
BID_ORDER_COLS = [f"bid_num_orders{i}" for i in range(1, 4)]
NUM_ORDER_COLS = ASK_ORDER_COLS + BID_ORDER_COLS
TRADE_COLS = ["deal_number", "volume", "amount"]
ADJUST_COLS = ["adjust_factor"]

BAR_COLS_3LEVEL = (
    ID_COLS
    + ADJUST_COLS
    + PRICE_BASE_COLS
    + TRADE_COLS
    + ASK_PRICE_COLS
    + BID_PRICE_COLS
    + ASK_VOLUME_COLS
    + BID_VOLUME_COLS
    + NUM_ORDER_COLS
)
