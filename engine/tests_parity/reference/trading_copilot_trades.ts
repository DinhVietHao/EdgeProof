import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

// The pinned producer supplies the runtime types across the dynamic import boundary.
type Timeframe = any;
type Candle = any;
type ConfluenceSignal = any;

const PRODUCER_COMMIT = 'ee60ee3b8fe7d242bba1b906313cc0a9328d08a0';
const FILE_PREFIX = 'trading-copilot-ee60ee3';
type Pass = 'raw' | 'filtered';
type Status = 'closed' | 'open_at_end';
interface TraceOrder {
  direction: 'bullish' | 'bearish';
  entryPrice: number;
  lotSize: number;
  stopLoss: number;
  tp1: number;
  tp2: number;
  netPnl: number;
}
interface Exit {
  bar: number;
  reason: 'sl' | 'breakeven_sl' | 'tp1' | 'tp2' | 'max_hold';
  price: number;
  lot: number;
  fee: number;
  net_pnl: number;
}

function directionLabel(direction: string): 'long' | 'short' {
  return direction === 'bullish' ? 'long' : 'short';
}

function createTrace(slice: number, pass: Pass, rows: string[]) {
  const pendingBars = new WeakMap<object, number>();
  const active = new WeakMap<TraceOrder, {
    signal_bar: number;
    direction: 'long' | 'short';
    kind: 'market' | 'limit';
    entry_price: number;
    fill_bar: number;
    initial_lot: number;
    stop_loss: number;
    tp1: number;
    tp2: number;
    exits: Exit[];
  }>();
  let stoppedAtBar: number | null = null;

  function position(order: TraceOrder) {
    const position = active.get(order);
    if (!position) throw new Error(`Missing trace for ${pass} slice ${slice} order at ${order.entryPrice}`);
    return position;
  }

  function record(order: TraceOrder, status: Status) {
    rows.push(JSON.stringify({ slice, pass, ...position(order), net_pnl: order.netPnl, status }));
  }

  function open(order: TraceOrder, signalBar: number, fillBar: number, kind: 'market' | 'limit') {
    active.set(order, {
      signal_bar: signalBar,
      direction: directionLabel(order.direction),
      kind,
      entry_price: order.entryPrice,
      fill_bar: fillBar,
      initial_lot: order.lotSize,
      stop_loss: order.stopLoss,
      tp1: order.tp1,
      tp2: order.tp2,
      exits: [],
    });
  }

  return {
    get stoppedAtBar() { return stoppedAtBar; },
    stop(bar: number) { stoppedAtBar = bar; },
    pend(order: object, bar: number) { pendingBars.set(order, bar); },
    fill(pending: object, order: TraceOrder, fillBar: number) {
      const signalBar = pendingBars.get(pending);
      if (signalBar === undefined) throw new Error(`Missing pending trace at ${pass} slice ${slice}, bar ${fillBar}`);
      open(order, signalBar, fillBar, 'limit');
    },
    open,
    exit(order: TraceOrder, exit: Exit, status?: 'closed') {
      position(order).exits.push(exit);
      if (status) record(order, status);
    },
    finish(orders: TraceOrder[]) {
      for (const order of orders) record(order, 'open_at_end');
    },
  };
}

let TRACE: ReturnType<typeof createTrace> | null = null;

function writeJsonl(path: string, rows: string[]) {
  writeFileSync(path, rows.length ? rows.join('\n') + '\n' : '');
}

// tsx treats EdgeProof's .ts entry point as CommonJS because it has no module
// package.json. Keep the awaited ESM producer imports inside the entry function.
async function main() {
  const producer = process.env.TRADING_COPILOT_DIR;
  if (!producer) throw new Error('Set TRADING_COPILOT_DIR to the pinned trading-copilot checkout');
  const [csvPath, outputDir, ...extra] = process.argv.slice(2);
  if (!csvPath || !outputDir || extra.length) {
    throw new Error('Usage: trading_copilot_trades.ts <csv path> <output dir>');
  }

  const src = resolve(producer, 'apps/backend/src');
  const { loadHistoricalData, transactionCost, computeLotSize, CONTRACT_SIZE } =
    await import(pathToFileURL(join(src, 'modules/pattern-detector/backtest/backtest-shared.util.ts')).href);
  const { analyzeCandlesWithCache, GEOMETRY_CONFIG, RISK_MANAGEMENT_CONFIG } =
    await import(pathToFileURL(join(src, 'modules/pattern-detector/pattern-detector.service.ts')).href);
  const { barsForHours } = await import(pathToFileURL(join(src, 'shared/utils/timeframe-scale.util.ts')).href);
  const { computeSMA } = await import(pathToFileURL(join(src, 'shared/utils/moving-average.util.ts')).href);
  const { MA_CROSSOVER_CONFIG } =
    await import(pathToFileURL(join(src, 'modules/pattern-detector/pattern-detector.config.ts')).href);
  const { computeATR } = await import(pathToFileURL(join(src, 'shared/utils/atr.util.ts')).href);

// ---- BEGIN VERBATIM P:12-275 ----
const DATA_FILE_PATH  = 'data/XAU_1h_data.csv';
const TIMEFRAME       = '1h';
const INITIAL_BALANCE = 1000;
const SLICE_COUNT     = 10;

// Cấu hình tham số thời gian thực và hệ số ATR mới
const DESIRED_MAX_HOLD_HOURS    = 120;
const DESIRED_MAX_PENDING_HOURS = 12;

const FIXED_ADVANCED_CONFIG = {
  slAtrMultiplier            : 2.5,
  advTp1AtrMultiplier        : 2.5,
  advTp2AtrMultiplier        : 5.5,
  stretchedEntryAtrMultiplier: 1.6,
};

// Số nến H1 gộp thành 1 nến khung lớn hơn
const H4_GROUP_SIZE = 4;
const D1_GROUP_SIZE = 24;

type Bias = 'bull' | 'bear' | null;

interface PendingOrder {
  direction        : 'bullish' | 'bearish';
  entryPrice       : number;
  stopLoss         : number;
  tp1              : number;
  tp2              : number;
  isWithMasterTrend: boolean;
  age              : number;
}

interface ActiveOrder {
  direction      : 'bullish' | 'bearish';
  entryPrice     : number;
  stopLoss       : number;
  tp1            : number;
  tp2            : number;
  lotSize        : number;
  age            : number;
  isBreakEven    : boolean;
  isPartialClosed: boolean;
  netPnl         : number;
}

interface SliceResult {
  label              : string;
  startDate          : string;
  endDate            : string;
  finalBalance       : number;
  maxDrawdown        : number;
  netWinRate         : number;
  totalTrades        : number;
  profitFactor       : number;
  avgWinLossRatio    : number;
  signalsBeforeFilter: number;
  signalsAfterFilter : number;
  /** Cùng slice, cùng config, chạy trên tín hiệu CHƯA lọc HTF — dùng để so sánh
   *  công bằng "có/không HTF filter" mà không đổi bất kỳ biến nào khác. */
  rawProfitFactor: number;
  rawTotalTrades : number;
  rawMaxDrawdown : number;
  rawNetWinRate  : number;
}

function buildHtfBiasMap(h1Candles: Candle[], groupSize: number): Map<string, Bias> {
  const biasMap = new Map<string, Bias>();
  const htfCloses: number[] = [];
  const htfGroupEndIndex: number[] = [];

  for (let start = 0; start < h1Candles.length; start += groupSize) {
    const end = Math.min(start + groupSize, h1Candles.length) - 1;
    htfCloses.push(h1Candles[end]!.close);
    htfGroupEndIndex.push(end);
  }

  const fastMA = computeSMA(htfCloses, MA_CROSSOVER_CONFIG.fastPeriod);
  const slowMA = computeSMA(htfCloses, MA_CROSSOVER_CONFIG.slowPeriod);
  const htfBias: Bias[] = htfCloses.map((_, idx) => {
    const f = fastMA[idx], s = slowMA[idx];
    return f == null || s == null ? null : f > s ? 'bull' : 'bear';
  });

  for (let groupIdx = 0; groupIdx < htfGroupEndIndex.length; groupIdx++) {
    const groupStart = groupIdx === 0 ? 0 : htfGroupEndIndex[groupIdx - 1]! + 1;
    const groupEnd = htfGroupEndIndex[groupIdx]!;
    const knownBias = groupIdx === 0 ? null : htfBias[groupIdx - 1]!;
    for (let h1Idx = groupStart; h1Idx <= groupEnd; h1Idx++) {
      biasMap.set(h1Candles[h1Idx]!.datetime, knownBias);
    }
  }

  return biasMap;
}

function applyHtfFilter(
  signals: ConfluenceSignal[],
  h4BiasMap: Map<string, Bias>,
  d1BiasMap: Map<string, Bias>
): { filtered: ConfluenceSignal[]; beforeCount: number; afterCount: number } {
  let beforeCount = 0;
  let afterCount = 0;

  const filtered = signals.map((sig) => {
    if (!sig.geometry) return sig;
    beforeCount++;

    const signalBias: Bias = sig.direction === 'bullish' ? 'bull' : 'bear';
    const h4Bias = h4BiasMap.get(sig.datetime) ?? null;
    const d1Bias = d1BiasMap.get(sig.datetime) ?? null;
    const htfAgrees = h4Bias === signalBias && d1Bias === signalBias;

    if (!htfAgrees) {
      const { geometry, ...rest } = sig;
      return rest;
    }
    afterCount++;
    return sig;
  });

  return { filtered, beforeCount, afterCount };
}

function runQuietBacktest(candles: Candle[], signals: ConfluenceSignal[], timeframe: string) {
  const signalMap = new Map(signals.map((s) => [s.datetime, s]));
  const wallet = { balance: INITIAL_BALANCE };
  let pendingOrders: PendingOrder[] = [];
  let activeOrders: ActiveOrder[] = [];
  let totalTrades = 0, netWin = 0;
  let grossProfitSum = 0, grossLossSum = 0;
  let peakBalance = INITIAL_BALANCE, maxDrawdown = 0;
  const BREAKEVEN_EPSILON = 0.01;

  // Quy đổi số nến động dựa trên số giờ cấu hình mong muốn
  const maxHoldBars = barsForHours(timeframe as Timeframe, DESIRED_MAX_HOLD_HOURS);
  const maxPendingBars = barsForHours(timeframe as Timeframe, DESIRED_MAX_PENDING_HOURS);
  
  // Tính toán mảng ATR độc lập cho vòng kiểm thử hiện tại
  const atrValues = computeATR(candles, 14);

  function recordClose(netPnl: number) {
    totalTrades++;
    if (netPnl > BREAKEVEN_EPSILON) { netWin++; grossProfitSum += netPnl; }
    else if (netPnl < -BREAKEVEN_EPSILON) { grossLossSum += Math.abs(netPnl); }
  }

  for (let i = 200; i < candles.length; i++) {
    const candle = candles[i]!;
    const currentAtr = atrValues[i] ?? 0;

    if (wallet.balance <= 0) {
      console.log(`  [Cảnh báo] Tài khoản cháy tại nến ${i} (${candle.datetime}) — dừng mô phỏng lát này.`);
      TRACE?.stop(i); // [trace]
      break;
    }

    pendingOrders = pendingOrders.filter((pending) => {
      pending.age++;
      const isBuy = pending.direction === 'bullish';
      const touched = isBuy ? candle.low <= pending.entryPrice : candle.high >= pending.entryPrice;
      if (touched) {
        const lotSize = computeLotSize(wallet.balance, pending.isWithMasterTrend, pending.entryPrice, pending.stopLoss);
        activeOrders.push({
          direction: pending.direction, entryPrice: pending.entryPrice, stopLoss: pending.stopLoss,
          tp1: pending.tp1, tp2: pending.tp2, lotSize, age: 0,
          isBreakEven: false, isPartialClosed: false, netPnl: 0,
        });
        TRACE?.fill(pending, activeOrders[activeOrders.length - 1]!, i); // [trace]
        return false;
      }
      return pending.age < maxPendingBars; // Áp dụng biến quy đổi động
    });

    activeOrders = activeOrders.filter((order) => {
      order.age++;
      const isBuy = order.direction === 'bullish';
      const hitSL = isBuy ? candle.low <= order.stopLoss : candle.high >= order.stopLoss;

      if (hitSL) {
        const grossLoss = Math.abs(order.entryPrice - order.stopLoss) * CONTRACT_SIZE * order.lotSize;
        const fee = transactionCost(order.lotSize);
        order.netPnl -= grossLoss + fee;
        wallet.balance -= grossLoss + fee;
        recordClose(order.netPnl);
        TRACE?.exit(order, { bar: i, reason: order.isBreakEven ? 'breakeven_sl' : 'sl', price: order.stopLoss, lot: order.lotSize, fee, net_pnl: -grossLoss - fee }, 'closed'); // [trace]
        return false;
      }

      // pipsFavorable chỉ tính khi giá đi ĐÚNG hướng lệnh.
      const pipsFavorable = isBuy ? candle.close - order.entryPrice : order.entryPrice - candle.close;
      if (pipsFavorable >= currentAtr * RISK_MANAGEMENT_CONFIG.breakevenAtrMultiplier && !order.isBreakEven) {
        order.stopLoss = order.entryPrice;
        order.isBreakEven = true;
      }

      if (!order.isPartialClosed) {
        const hitTP1 = isBuy ? candle.high >= order.tp1 : candle.low <= order.tp1;
        if (hitTP1) {
          const closedLot = order.lotSize / 2;
          const grossProfit = Math.abs(order.tp1 - order.entryPrice) * CONTRACT_SIZE * closedLot;
          const fee = transactionCost(closedLot);
          order.netPnl += grossProfit - fee;
          wallet.balance += grossProfit - fee;
          TRACE?.exit(order, { bar: i, reason: 'tp1', price: order.tp1, lot: closedLot, fee, net_pnl: grossProfit - fee }); // [trace]
          order.lotSize -= closedLot;
          order.isPartialClosed = true;
        }
      }

      const hitTP2 = isBuy ? candle.high >= order.tp2 : candle.low <= order.tp2;
      if (hitTP2) {
        const grossProfit = Math.abs(order.tp2 - order.entryPrice) * CONTRACT_SIZE * order.lotSize;
        const fee = transactionCost(order.lotSize);
        order.netPnl += grossProfit - fee;
        wallet.balance += grossProfit - fee;
        recordClose(order.netPnl);
        TRACE?.exit(order, { bar: i, reason: 'tp2', price: order.tp2, lot: order.lotSize, fee, net_pnl: grossProfit - fee }, 'closed'); // [trace]
        return false;
      }

      if (order.age >= maxHoldBars) { // Áp dụng biến quy đổi động
        const grossPnl = (isBuy ? candle.close - order.entryPrice : order.entryPrice - candle.close) * CONTRACT_SIZE * order.lotSize;
        const fee = transactionCost(order.lotSize);
        order.netPnl += grossPnl - fee;
        wallet.balance += grossPnl - fee;
        recordClose(order.netPnl);
        TRACE?.exit(order, { bar: i, reason: 'max_hold', price: candle.close, lot: order.lotSize, fee, net_pnl: grossPnl - fee }, 'closed'); // [trace]
        return false;
      }
      return true;
    });

    const sig = signalMap.get(candle.datetime);
    const geo = sig?.geometry?.advanced as any;
    if (geo) {
      const direction: 'bullish' | 'bearish' = sig!.direction === 'bullish' ? 'bullish' : 'bearish';
      if (geo.strategy === 'market') {
        const lotSize = computeLotSize(wallet.balance, geo.isWithMasterTrend, geo.entryPrice, geo.stopLoss);
        activeOrders.push({
          direction, entryPrice: geo.entryPrice, stopLoss: geo.stopLoss,
          tp1: geo.takeProfit1, tp2: geo.takeProfit2, lotSize, age: 0,
          isBreakEven: false, isPartialClosed: false, netPnl: 0,
        });
        TRACE?.open(activeOrders[activeOrders.length - 1]!, i, i, 'market'); // [trace]
      } else {
        pendingOrders.push({
          direction, entryPrice: geo.entryPrice, stopLoss: geo.stopLoss,
          tp1: geo.takeProfit1, tp2: geo.takeProfit2,
          isWithMasterTrend: geo.isWithMasterTrend, age: 0,
        });
        TRACE?.pend(pendingOrders[pendingOrders.length - 1]!, i); // [trace]
      }
    }

    if (wallet.balance > peakBalance) peakBalance = wallet.balance;
    const drawdown = ((peakBalance - wallet.balance) / peakBalance) * 100;
    if (drawdown > maxDrawdown) maxDrawdown = drawdown;
  }

  TRACE?.finish(activeOrders); // [trace]
  const lossCount = totalTrades - netWin;
  const avgWin = netWin > 0 ? grossProfitSum / netWin : 0;
  const avgLoss = lossCount > 0 ? grossLossSum / lossCount : 0;

  return {
    finalBalance: wallet.balance,
    maxDrawdown,
    netWinRate: totalTrades > 0 ? (netWin / totalTrades) * 100 : 0,
    totalTrades,
    profitFactor: grossLossSum > 0 ? grossProfitSum / grossLossSum : (grossProfitSum > 0 ? Infinity : 0),
    avgWinLossRatio: avgLoss > 0 ? avgWin / avgLoss : (avgWin > 0 ? Infinity : 0),
  };
}
// ---- END VERBATIM P:12-275 ----

  function runPass(slice: number, pass: Pass, candles: Candle[], signals: ConfluenceSignal[], rows: string[]) {
    const trace = createTrace(slice, pass, rows);
    TRACE = trace;
    try {
      const result = runQuietBacktest(candles, signals, TIMEFRAME);
      return {
        pf: result.profitFactor,
        trades: result.totalTrades,
        max_dd: result.maxDrawdown,
        final_balance: result.finalBalance,
        stopped_at_bar: trace.stoppedAtBar,
      };
    } finally {
      TRACE = null;
    }
  }

  const allCandles: Candle[] = loadHistoricalData(csvPath);
  Object.assign(GEOMETRY_CONFIG, FIXED_ADVANCED_CONFIG);
  const h4BiasMap = buildHtfBiasMap(allCandles, H4_GROUP_SIZE);
  const d1BiasMap = buildHtfBiasMap(allCandles, D1_GROUP_SIZE);

  const sliceSize = Math.floor(allCandles.length / SLICE_COUNT);
  const signalRows: string[] = [];
  const tradeRows: string[] = [];
  const slices = [];

  for (let s = 0; s < SLICE_COUNT; s++) {
    const start = s * sliceSize;
    const end = s === SLICE_COUNT - 1 ? allCandles.length : start + sliceSize;
    const candles = allCandles.slice(start, end);
    if (candles.length < 250) continue;

    const slice = s + 1;
    const { recompute } = analyzeCandlesWithCache(candles, '1h');
    const rawSignals: ConfluenceSignal[] = recompute();
    const { filtered, beforeCount, afterCount } = applyHtfFilter(rawSignals, h4BiasMap, d1BiasMap);
    const barByDatetime = new Map(candles.map((candle, bar) => [candle.datetime, bar]));
    for (const [index, signal] of rawSignals.entries()) {
      if (!signal.geometry) continue;
      const geo = signal.geometry.advanced;
      const datetime = signal.datetime;
      const bar = barByDatetime.get(datetime);
      if (bar === undefined) throw new Error(`No matching bar for slice ${slice} signal at ${datetime}`);
      signalRows.push(JSON.stringify({
        slice, bar, datetime, direction: directionLabel(signal.direction),
        strategy: geo.strategy,
        entry_price: geo.entryPrice,
        stop_loss: geo.stopLoss,
        tp1: geo.takeProfit1,
        tp2: geo.takeProfit2,
        with_master_trend: geo.isWithMasterTrend,
        h4_bias: h4BiasMap.get(datetime) ?? null,
        d1_bias: d1BiasMap.get(datetime) ?? null,
        kept_by_htf: Boolean(filtered[index].geometry),
      }));
    }

    const filteredResult = runPass(slice, 'filtered', candles, filtered, tradeRows);
    const rawResult = runPass(slice, 'raw', candles, rawSignals, tradeRows);
    slices.push({
      slice, start, end,
      start_datetime: candles[0].datetime,
      end_datetime: candles[candles.length - 1].datetime,
      signals_before: beforeCount,
      signals_after: afterCount,
      raw: rawResult,
      filtered: filteredResult,
    });
  }

  const meanPf = (pass: Pass) =>
    slices.reduce((sum, s) => sum + (isFinite(s[pass].pf) ? s[pass].pf : 0), 0) / slices.length;
  const worstDrawdown = (pass: Pass) => Math.max(...slices.map((s) => s[pass].max_dd));
  const summary = {
    producer_commit: PRODUCER_COMMIT,
    data_sha256: createHash('sha256').update(readFileSync(csvPath)).digest('hex'),
    slices,
    raw_mean_pf: meanPf('raw'),
    filtered_mean_pf: meanPf('filtered'),
    raw_worst_max_dd: worstDrawdown('raw'),
    filtered_worst_max_dd: worstDrawdown('filtered'),
  };

  mkdirSync(outputDir, { recursive: true });
  writeJsonl(join(outputDir, `${FILE_PREFIX}-signals.jsonl`), signalRows);
  writeJsonl(join(outputDir, `${FILE_PREFIX}-trades.jsonl`), tradeRows);
  const summaryJson = JSON.stringify(summary, (_, value) => value === Infinity ? 'Infinity' : value, 2);
  writeFileSync(join(outputDir, `${FILE_PREFIX}-summary.json`), summaryJson + '\n');

  function printParity(pass: Pass, label: string, mean: number, worst: number) {
    const pf = slices.map((s) => s[pass].pf.toFixed(2)).join(' ');
    const trades = slices.map((s) => s[pass].trades).join(' ');
    console.log(`${label} — PF: ${pf} | trades: ${trades} | mean PF ${mean.toFixed(2)} | worst maxDD ${worst.toFixed(1)}%.`);
  }
  printParity('raw', 'Raw, per slice', summary.raw_mean_pf, summary.raw_worst_max_dd);
  printParity('filtered', 'HTF-filtered', summary.filtered_mean_pf, summary.filtered_worst_max_dd);
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
