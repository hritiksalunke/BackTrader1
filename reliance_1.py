import backtrader as bt
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime

# -------------------------
# Strategy
# -------------------------
class EMACrossover4H(bt.Strategy):
    params = dict(stop_loss=0.05, capital=5000.0, risk_pct=0.05)

    def __init__(self):
        self.ema9 = bt.indicators.EMA(self.data.close, period=9)
        self.ema25 = bt.indicators.EMA(self.data.close, period=25)
        self.entry_price = None
        self.buy_order = None
        self.stop_order = None
        self.trade_log = []
        self.equity = []

    def notify_order(self, order):
        # clear pending order reference when completed/cancelled/rejected
        if order.status in [order.Completed]:
            if order.isbuy():
                # record executed entry price and place stop order
                self.entry_price = order.executed.price
                # calculate stop price (5% below entry)
                stop_price = round(self.entry_price * (1 - self.p.stop_loss), 2)
                # place stop sell order to protect the position
                # cancel existing stop if any
                if self.stop_order:
                    try:
                        self.cancel(self.stop_order)
                    except Exception:
                        pass
                self.stop_order = self.sell(exectype=bt.Order.Stop, price=stop_price, size=order.executed.size)
                # log buy
                self.trade_log.append({
                    'type': 'BUY',
                    'price': order.executed.price,
                    'size': order.executed.size,
                    'dt': self.data.datetime.date(0).isoformat()
                })
            elif order.issell():
                # if a stop order executed, it will appear here as a sell
                self.trade_log.append({
                    'type': 'SELL',
                    'price': order.executed.price,
                    'size': order.executed.size,
                    'dt': self.data.datetime.date(0).isoformat()
                })
                # clear entry and stop refs
                self.entry_price = None
                self.stop_order = None
            # clear buy_order reference
            if order == self.buy_order:
                self.buy_order = None

        elif order.status in [order.Canceled, order.Rejected]:
            # clear references
            if order == self.buy_order:
                self.buy_order = None
            if order == self.stop_order:
                self.stop_order = None

    def next(self):
        # record equity each bar
        self.equity.append({'dt': self.data.datetime.date(0).isoformat(),
                            'value': float(self.broker.getvalue())})

        # avoid new actions while an order is pending
        if self.buy_order or self.stop_order and self.stop_order.status in [bt.Order.Submitted, bt.Order.Accepted]:
            # allow stop order to remain active; don't place new buys while pending buy exists
            pass

        # Entry: detect fresh crossover (9 EMA crosses above 25 EMA)
        if not self.position:
            if self.ema9[0] > self.ema25[0] and self.ema9[-1] <= self.ema25[-1]:
                entry_price = float(self.data.close[0])
                risk_per_trade = float(self.p.capital * self.p.risk_pct)  # ₹250 fixed as per your setup
                stop_loss_amount = entry_price * float(self.p.stop_loss)
                if stop_loss_amount <= 0:
                    return
                qty = int(risk_per_trade / stop_loss_amount)
                # ensure qty * price <= available cash
                max_affordable = int(self.broker.getcash() // entry_price)
                qty = min(qty, max_affordable)
                if qty <= 0:
                    return
                # place market buy
                self.buy_order = self.buy(size=qty)

        # Exit on EMA cross down (fresh cross) — cancel stop order and close
        else:
            if self.ema9[0] < self.ema25[0] and self.ema9[-1] >= self.ema25[-1]:
                # cancel stop order if exists
                if self.stop_order:
                    try:
                        self.cancel(self.stop_order)
                    except Exception:
                        pass
                    self.stop_order = None
                self.close()

# -------------------------
# Data preparation: download and resample to 4H
# -------------------------
def download_and_resample_4h(ticker, start, end):
    import pandas as pd
    import numpy as np
    import yfinance as yf

    # Try common hourly interval names used by different yfinance/pandas versions
    for interval in ('60m', '1h'):
        try:
            df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
            if df is not None and not df.empty:
                break
        except Exception:
            df = None

    if df is None or df.empty:
        raise ValueError(f"No intraday hourly data for {ticker} between {start} and {end}")

    # Ensure DatetimeIndex and drop timezone
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, 'tz', None) is not None:
        df.index = df.index.tz_convert(None)

    # If MultiIndex columns (multiple tickers), flatten or select ticker block
    if isinstance(df.columns, pd.MultiIndex):
        # If top-level contains ticker, select it
        if ticker in df.columns.levels[0]:
            df = df[ticker].copy()
        else:
            df.columns = [' '.join(map(str, c)).strip() for c in df.columns.values]

    # Normalize column names like "Close RELIANCE.NS" -> "Close"
    new_cols = []
    for c in df.columns:
        if isinstance(c, str) and ' ' in c:
            new_cols.append(c.split(' ')[0])
        else:
            new_cols.append(c)
    df.columns = new_cols

    # Map common variants to standard names
    col_map = {}
    for c in df.columns:
        lc = c.lower()
        if 'open' in lc:
            col_map[c] = 'Open'
        elif 'high' in lc:
            col_map[c] = 'High'
        elif 'low' in lc:
            col_map[c] = 'Low'
        elif 'close' in lc and 'adj' not in lc:
            col_map[c] = 'Close'
        elif 'adj' in lc and 'close' in lc:
            col_map[c] = 'Adj Close'
        elif 'volume' in lc:
            col_map[c] = 'Volume'
        else:
            col_map[c] = c
    df = df.rename(columns=col_map)

    # Keep only OHLCV columns and drop rows with NaNs/infs
    keep = [c for c in ['Open','High','Low','Close','Volume'] if c in df.columns]
    df = df[keep].replace([np.inf, -np.inf], np.nan).dropna(how='any')
    if df.empty:
        raise ValueError("DataFrame is empty after cleaning OHLCV columns")

    # Resample to 4-hour safely (try lowercase freq first, fallback to Timedelta)
    df4 = None
    for freq in ('4h', '4H'):
        try:
            df4 = df.resample(freq).agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            }).dropna(how='any')
            break
        except ValueError:
            df4 = None

    if df4 is None:
        df4 = df.resample(pd.Timedelta(hours=4)).agg({
            'Open': 'first',
            'High': 'max',
            'Low': 'min',
            'Close': 'last',
            'Volume': 'sum'
        }).dropna(how='any')

    # Final validation
    required = {'Open','High','Low','Close'}
    if not required.issubset(set(df4.columns)):
        raise ValueError(f"Resampled DataFrame missing required OHLC columns: {list(df4.columns)}")

    return df4


# -------------------------
# Runner with analyzers and outputs
# -------------------------
def run_backtest_4h(ticker, start, end, cash=5000.0):
    df4 = download_and_resample_4h(ticker, start, end)
    datafeed = bt.feeds.PandasData(dataname=df4)

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=0.0003)  # example commission
    cerebro.adddata(datafeed)
    cerebro.addstrategy(EMACrossover4H)

    # analyzers
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe', timeframe=bt.TimeFrame.Days, annualize=True)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='timereturn')

    results = cerebro.run()
    strat = results[0]

    # collect analyzers
    sharpe = strat.analyzers.sharpe.get_analysis()
    dd = strat.analyzers.drawdown.get_analysis()
    trades = strat.analyzers.trades.get_analysis()
    timereturn = strat.analyzers.timereturn.get_analysis()

    start_value = cash
    end_value = cerebro.broker.getvalue()
    total_return = (end_value / start_value - 1) * 100

    # compute CAGR from timereturn if available
    cagr = None
    if timereturn:
        tr = pd.Series(timereturn)
        tr.index = pd.to_datetime(tr.index)
        cum = (1 + tr).cumprod()
        days = (cum.index[-1] - cum.index[0]).days
        if days > 0:
            cagr = (cum.iloc[-1]) ** (365.0 / days) - 1

    # trade stats
    total_trades = getattr(trades.total, 'closed', None) or trades.get('total', {}).get('closed', None)
    won = getattr(trades.won, 'total', None) or trades.get('won', {}).get('total', None)
    win_rate = (won / total_trades * 100) if total_trades and won is not None else None

    summary = {
        'ticker': ticker,
        'start_value': start_value,
        'end_value': end_value,
        'total_return_pct': total_return,
        'cagr_pct': float(cagr) * 100 if cagr is not None else None,
        'sharpe': sharpe.get('sharperatio', None) if isinstance(sharpe, dict) else None,
        'max_drawdown_pct': dd.get('max', {}).get('drawdown', None) if isinstance(dd, dict) else None,
        'total_trades': total_trades,
        'win_rate_pct': win_rate,
        'trade_log': getattr(strat, 'trade_log', []),
        'equity': getattr(strat, 'equity', [])
    }
    return summary

# -------------------------
# Example run
# -------------------------
if __name__ == "__main__":
    ticker = "ICICIBANK.NS"   # or '^NSEI' (index) but position sizing by shares is for stocks
    start = "2025-04-01"
    end = "2026-04-01"

    res = run_backtest_4h(ticker, start, end, cash=5000.0)
    import json
    print(json.dumps({k: v for k, v in res.items() if k not in ['trade_log','equity']}, indent=2))
    # save trade log and equity if needed
    pd.DataFrame(res['trade_log']).to_csv(f"trades_{ticker.replace('.','_')}.csv", index=False)
    pd.DataFrame(res['equity']).to_csv(f"equity_{ticker.replace('.','_')}.csv", index=False)
