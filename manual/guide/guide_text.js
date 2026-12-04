// Text of the timing guide. Field names stay in English in both versions,
// since they are the labels the program shows.
const bl = (items) => items.map((x, i) => ({ text: x, options: { bullet: true, breakLine: i < items.length - 1 } }));

module.exports = {
  en: {
    font: "Calibri", headFont: "Cambria",
    lang: "en-GB", sz: { deck: 40, notes: 13.5, formula: 21, howTo: 13 },
    deckTitle: "Timing a synapse measurement in SYNAPSYS",
    deckSub: "How to choose the pulse width, the delays, the period, the NPLC and the number of samples",
    deckFoot: "Characterisation module, version 5.28 · Basic, SRDP and STDP modes",
    footer: "SYNAPSYS · timing guide",
    s2: {
      title: "One period of a pulse-read measurement",
      stimRow: "Stimulus channel", readRow: "Read channel",
      stimWidth: "Stim Width", readDelay: "Read Delay", settle: "Read Settle Delay",
      integ: "N × NPLC / f", rest: "rest until the next pulse", period: "Stim Period",
      notes: bl([
        "The stimulus channel applies Stim Level during Stim Width, then returns to 0.",
        "Read Delay later, the read channel goes to Read Voltage and waits Read Settle Delay so that the current range settles.",
        "It then takes N readings of NPLC power-line cycles each (N = Samples per Pulse, f = mains frequency) and returns to 0 V.",
        "The rest of the period is waited on the instrument timer, so that errors do not accumulate.",
      ]),
    },
    s3: {
      title: "The shortest period the instrument can deliver",
      formula: "Stim Period ≥ Stim Width + Read Delay + Read Settle Delay + N × NPLC / f + ~2 ms",
      exampleLabel: "Example: 1 ms pulse, 1 ms delay, 0.5 ms settle, one reading at NPLC 0.05 (1 ms at 50 Hz)",
      p1: "Stim Width 1 ms", p2: "Read Delay 1 ms", p3: "Settle 0.5 ms", p4: "Reading 1 ms", p5: "Commands ~2 ms",
      periodMark: "Stim Period = 10 ms", minMark: "minimum 5.5 ms",
      bullets: bl([
        "The ~2 ms is the command latency of one pulse (level changes, measurement call, timer check), measured on a 2636B.",
        "The Read Pulse Width does not appear in the sum: it is the budget the readings must fit in, it adds no time by itself.",
        "A shorter period is not refused: the train then runs as fast as the instrument can and the report says that the period was NOT delivered.",
      ]),
    },
    s4: {
      title: "What the NPLC sets",
      cards: [
        { big: "20 ms", head: "Integration time", body: "One reading integrates the current during NPLC power-line cycles: 1 NPLC = 20 ms at 50 Hz and 16.7 ms at 60 Hz. The 2600 accepts 0.001 to 25 NPLC." },
        { big: "1, 2, 3…", head: "Mains rejection", body: "An integer NPLC integrates whole mains cycles, so the 50 or 60 Hz pickup averages out. Below 1 NPLC nothing rejects it, and it appears as scatter from pulse to pulse." },
        { big: "×4 → ½", head: "Noise", body: "The random noise decreases with the total integration time N × NPLC: four times longer gives about half the noise. A lower NPLC is faster and noisier." },
      ],
      foot: "Mains Frequency is detected from the instrument by default; set it by hand only if the detection is not wanted.",
    },
    s5: {
      title: "The read window is a budget",
      rule: "N × NPLC / f must fit in the read window (Read Pulse Width)",
      body: bl([
        "The NPLC is used as entered and gives one reading per pulse; Samples per Pulse averages that number of readings (0 means one).",
        "A configuration that does not fit is refused before anything is sent to the instrument, with the NPLC that would fit. It is never shortened in silence.",
        "The read bias is held for Read Settle Delay plus the readings, so the Read Pulse Width adds no time on its own.",
        "In Visual (Self-Powered) mode the same rule applies, the window being Light Pulse Width minus Start Delay and End Margin.",
      ]),
      windowLabel: "Read window",
      case1: "3 samples at NPLC n: fits", case2: "1 sample at NPLC 3n: fits, same noise",
      case3: "4 samples at NPLC n: refused",
      refusal: "\"The read does not fit in the read window: 4 reading(s) at NPLC … take … ms against … ms. Lower the NPLC to … or less, reduce the number of samples, or widen the read window.\"",
    },
    s6: {
      title: "Choosing the NPLC from the read window",
      alt: "Log-log chart of NPLC against the read window with the limit lines for 1, 5, 10 and 50 samples",
      howTo: bl([
        "Choose the read you can afford: a short read disturbs the device less and allows a shorter period.",
        "Go up to the line of your number of samples: that NPLC is the longest that fits, hence the quietest.",
        "Above the line the run is refused.",
        "For a 1 ms read window: NPLC 0.05 with 1 sample, 0.01 with 5, 0.005 with 10, 0.001 with 50.",
      ]),
    },
    s7: {
      title: "Samples or a longer integration",
      cols: [
        { head: "Below 1 NPLC", rec: "One sample, NPLC = read window × f",
          body: "N samples at NPLC n give about the same noise as one sample at N × n, since the total integration is the same. The single reading has no gaps between conversions and no conversion overhead, so it is the better choice. Example: a 1 ms read window at 50 Hz takes NPLC 0.05." },
        { head: "From 1 NPLC up", rec: "Integer NPLC, then add samples",
          body: "Keep an integer NPLC so that the mains pickup is rejected, and add samples when the read can be long. Example: a 100 ms read window at 50 Hz takes NPLC 1 with 5 samples." },
      ],
      caveat: "Each reading also has a conversion overhead that the check does not count. Many samples at a very low NPLC therefore last longer than their integration time: 50 samples at NPLC 0.001 integrate for 1 ms but take several ms.",
    },
    s8: {
      title: "Current range and settling",
      head: ["Compliance up to", "Current range", "Settling time"],
      tableNote: "Settling: about 6 time constants of the range (2600A reference manual, Table 4-4).",
      body: bl([
        "The current range is fixed for the whole run: it is the smallest range that contains the compliance.",
        "Set the compliance just above the largest current you expect, potentiation included: a range far above the current reads it with poor resolution.",
        "Read Settle Delay should be at least the settling time of that range. A shorter value is not refused, but the end-of-run report gives a settling warning, because the first readings are still drifting.",
      ]),
    },
    s9: {
      title: "Timing limits and the end-of-run report",
      rows: [
        { head: "No accumulated drift", body: "Each pulse is placed on an absolute timer that starts once, so a late pulse does not shift the following ones." },
        { head: "Jitter of about 0.1 ms", body: "The instrument dispatches commands with about 0.1 ms of jitter. In field tests, drift alerts appear when a pulse width, a delay or the read is 1 ms or less." },
        { head: "Period delivered", body: "The instrument counts every pulse that missed its period, and the timestamps are checked after the run. The report says delivered, NOT delivered, or unverified." },
        { head: "Drift tolerance", body: "A pulse is flagged when its period deviates by more than a quarter of the shortest of Stim Width, Read Delay, Read Settle Delay and Read Pulse Width, kept between 0.1 and 1 ms." },
      ],
    },
    s10: {
      title: "Worked example: a CdTe cell read at 0.05 V",
      intro: "The conductance is 12 to 25 µS, so the read current is 0.6 to 1.3 µA. Mains at 50 Hz.",
      steps: [
        { head: "Range", body: "Compliance 10 µA: 10 µA range, settling 0.5 ms. (1 µA would be exceeded during potentiation.)" },
        { head: "Settle", body: "Read Settle Delay 0.5 ms." },
        { head: "Read", body: "Read Pulse Width 1 ms, one sample, NPLC 0.05 from the chart." },
        { head: "Stimulus", body: "Stim Width 1 ms, Read Delay 1 ms." },
      ],
      result: "Minimum period 1 + 1 + 0.5 + 1 + 2 = 5.5 ms, so Stim Period = 10 ms leaves a comfortable margin",
    },
    s11: {
      title: "Design checklist",
      items: [
        "Choose the stimulus: Stim Level and Stim Width.",
        "Choose Read Delay, the time between the end of the pulse and the read.",
        "Set the compliance just above the largest current, then Read Settle Delay at least the settling time of that range.",
        "Choose the Read Pulse Width and take the NPLC from the chart; below 1 NPLC use one sample.",
        "Set the Stim Period above the minimum with some margin, and keep every time above about 1 ms where possible.",
        "After the run, read the report: execution path lua, period delivered, and any settling or drift warning.",
      ],
    },
  },

  ja: {
    font: "Yu Gothic", headFont: "Yu Gothic",
    lang: "ja-JP", sz: { deck: 34, notes: 12.5, formula: 18, howTo: 12 },
    deckTitle: "SYNAPSYSにおけるシナプス測定のタイミング設計",
    deckSub: "パルス幅・遅延・周期・NPLC・サンプル数の決め方",
    deckFoot: "キャラクタリゼーションモジュール バージョン5.28 · Basic、SRDP、STDPモード",
    footer: "SYNAPSYS · タイミングガイド",
    s2: {
      title: "パルス・リード測定の1周期",
      stimRow: "刺激チャンネル", readRow: "読み出しチャンネル",
      stimWidth: "Stim Width", readDelay: "Read Delay", settle: "Read Settle Delay",
      integ: "N × NPLC / f", rest: "次のパルスまで待機", period: "Stim Period",
      notes: bl([
        "刺激チャンネルはStim Widthの間Stim Levelを印加し、0に戻ります",
        "Read Delayの後、読み出しチャンネルがRead Voltageに上がり、電流レンジが安定するまでRead Settle Delayだけ待ちます",
        "その後、NPLC電源周期ずつN回測定し(N = Samples per Pulse、f = 電源周波数)、0 Vに戻ります",
        "周期の残りは装置内タイマーで待つため、誤差は累積しません",
      ]),
    },
    s3: {
      title: "装置が実現できる最短周期",
      formula: "Stim Period ≥ Stim Width + Read Delay + Read Settle Delay + N × NPLC / f + 約2 ms",
      exampleLabel: "例：パルス1 ms、遅延1 ms、安定化0.5 ms、NPLC 0.05で1回測定(50 Hzで1 ms)",
      p1: "Stim Width 1 ms", p2: "Read Delay 1 ms", p3: "安定化 0.5 ms", p4: "測定 1 ms", p5: "コマンド 約2 ms",
      periodMark: "Stim Period = 10 ms", minMark: "最短 5.5 ms",
      bullets: bl([
        "約2 msは1パルスあたりのコマンド遅延(レベル変更、測定呼び出し、タイマー確認)で、2636Bで実測した値です。",
        "Read Pulse Widthは和に含まれません。測定が収まるべき枠であり、それ自体は時間を追加しません。",
        "短すぎる周期は拒否されません。装置の最高速度で実行され、レポートに周期が達成されなかったと表示されます。",
      ]),
    },
    s4: {
      title: "NPLCが決めるもの",
      cards: [
        { big: "20 ms", head: "積分時間", body: "1回の測定はNPLC電源周期の間電流を積分します。1 NPLCは50 Hzで20 ms、60 Hzで16.7 msです。2600は0.001〜25 NPLCに対応します。" },
        { big: "1, 2, 3…", head: "電源ノイズ除去", body: "整数NPLCでは電源周期全体を積分するため、50/60 Hzのノイズが平均化されます。1 NPLC未満では除去されず、パルス間のばらつきとして現れます。" },
        { big: "×4 → ½", head: "ノイズ", body: "ランダムノイズは総積分時間N × NPLCとともに減少します。4倍長くするとノイズは約半分です。NPLCを下げると速くなりますが、ノイズは増えます。" },
      ],
      foot: "Mains Frequencyは既定で装置から検出されます。検出を使わない場合のみ手動で設定してください。",
    },
    s5: {
      title: "読み出し窓は時間の枠",
      rule: "N × NPLC / fは読み出し窓(Read Pulse Width)以内に収まる必要がある",
      body: bl([
        "NPLCは入力した値がそのまま使われ、1パルスにつき1回測定します。Samples per Pulseはその回数だけ平均します(0は1回)。",
        "収まらない設定は、装置に何も送る前に拒否され、収まるNPLCが表示されます。黙って短縮されることはありません。",
        "読み出しバイアスはRead Settle Delayと測定の間だけ保持されるため、Read Pulse Widthそのものは時間を追加しません。",
        "Visual (Self-Powered)モードでも同じ規則で、枠はLight Pulse WidthからStart DelayとEnd Marginを引いた時間です。",
      ]),
      windowLabel: "読み出し窓",
      case1: "NPLC nで3サンプル：収まる", case2: "NPLC 3nで1サンプル：収まる、同じノイズ",
      case3: "NPLC nで4サンプル：拒否",
      refusal: "\"The read does not fit in the read window: 4 reading(s) at NPLC … take … ms against … ms. Lower the NPLC to … or less, reduce the number of samples, or widen the read window.\"",
    },
    s6: {
      title: "読み出し窓からNPLCを選ぶ",
      alt: "読み出し窓に対するNPLCの両対数グラフ。サンプル数1、5、10、50の上限線",
      howTo: bl([
        "許容できる読み出し時間を選びます。短い読み出しはデバイスへの影響が小さく、周期も短くできます。",
        "サンプル数の線まで上がります。そのNPLCが収まる最長、つまり最も低ノイズの値です。",
        "線より上では測定は拒否されます。",
        "読み出し窓1 msの場合：1サンプルでNPLC 0.05、5で0.01、10で0.005、50で0.001。",
      ]),
    },
    s7: {
      title: "サンプル数か、長い積分か",
      cols: [
        { head: "1 NPLC未満", rec: "1サンプル、NPLC = 読み出し窓 × f",
          body: "NPLC nでNサンプルは、総積分時間が同じなので、NPLC N × nで1サンプルとほぼ同じノイズです。1回の測定には変換間の空白も変換オーバーヘッドもないため、こちらが有利です。例：50 Hzで読み出し窓1 msならNPLC 0.05。" },
        { head: "1 NPLC以上", rec: "整数NPLCにしてサンプルを追加",
          body: "電源ノイズを除去するためNPLCを整数に保ち、読み出しを長くできる場合はサンプルを追加します。例：50 Hzで読み出し窓100 msならNPLC 1で5サンプル。" },
      ],
      caveat: "各測定には、チェックに含まれない変換オーバーヘッドもあります。そのため、非常に低いNPLCで多数のサンプルを取ると積分時間より長くかかります。NPLC 0.001で50サンプルは積分1 msですが、実際には数msかかります。",
    },
    s8: {
      title: "電流レンジと安定化時間",
      head: ["コンプライアンス上限", "電流レンジ", "安定化時間"],
      tableNote: "安定化時間：レンジの時定数の約6倍(2600Aリファレンスマニュアル 表4-4)。",
      body: bl([
        "電流レンジは測定中固定で、コンプライアンスを含む最小のレンジになります。",
        "コンプライアンスは、ポテンシエーションを含めて予想される最大電流のすぐ上に設定してください。電流より大きすぎるレンジでは分解能が低くなります。",
        "Read Settle Delayはそのレンジの安定化時間以上にしてください。短くても拒否はされませんが、最初の測定値がまだ変化しているため、終了レポートに安定化の警告が出ます。",
      ]),
    },
    s9: {
      title: "タイミングの限界と終了レポート",
      rows: [
        { head: "誤差の累積なし", body: "各パルスは一度だけ開始する絶対タイマーに配置されるため、遅れたパルスが後続のパルスをずらすことはありません。" },
        { head: "約0.1 msのジッタ", body: "装置はコマンドを約0.1 msのジッタで実行します。実測では、パルス幅、遅延、読み出しが1 ms以下になるとドリフト警告が出ます。" },
        { head: "周期の達成", body: "装置は周期に間に合わなかったパルスをすべて数え、測定後にタイムスタンプも確認されます。レポートは達成、未達成、未検証のいずれかを示します。" },
        { head: "ドリフトの許容値", body: "Stim Width、Read Delay、Read Settle Delay、Read Pulse Widthのうち最短のものの1/4(0.1〜1 msの範囲)を超えて周期がずれたパルスに警告が出ます。" },
      ],
    },
    s10: {
      title: "計算例：0.05 Vで読み出すCdTeセル",
      intro: "コンダクタンスは12〜25 µSなので、読み出し電流は0.6〜1.3 µAです。電源は50 Hz。",
      steps: [
        { head: "レンジ", body: "コンプライアンス10 µA:10 µAレンジ、安定化0.5 ms。(1 µAではポテンシエーション中に超えてしまう)" },
        { head: "安定化", body: "Read Settle Delay 0.5 ms。" },
        { head: "読み出し", body: "Read Pulse Width 1 ms、1サンプル、グラフからNPLC 0.05。" },
        { head: "刺激", body: "Stim Width 1 ms、Read Delay 1 ms。" },
      ],
      result: "最短周期 1 + 1 + 0.5 + 1 + 2 = 5.5 ms。Stim Period = 10 msなら十分な余裕があります",
    },
    s11: {
      title: "設計チェックリスト",
      items: [
        "刺激を決める：Stim LevelとStim Width。",
        "Read Delay(パルス終了から読み出しまでの時間)を決める。",
        "コンプライアンスを最大電流のすぐ上に設定し、Read Settle Delayをそのレンジの安定化時間以上にする。",
        "Read Pulse Widthを決め、グラフからNPLCを選ぶ。1 NPLC未満では1サンプルにする。",
        "Stim Periodを最短周期より余裕をもって長くし、可能な限りすべての時間を約1 ms以上に保つ。",
        "測定後にレポートで、実行経路lua、周期の達成、安定化やドリフトの警告を確認する。",
      ],
    },
  },
};
