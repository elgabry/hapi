(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.QuantitySeasonal = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const MONTHS = {
    en: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    ar: ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"],
  };

  const LABELS = {
    previous_month: {
      en: "Change from previous month",
      ar: "التغير عن الشهر السابق",
    },
    same_month_last_year: {
      en: "Change from same month last year",
      ar: "التغير عن الشهر نفسه من العام السابق",
    },
    same_month_reference_average: {
      en: "Change from five-year same-month average",
      ar: "التغير عن متوسط الشهر نفسه خلال الأعوام الخمسة السابقة",
    },
    gerd_reference_average: {
      en: "Change from average for the same month since completion of the fourth and final filling",
      ar: "التغير عن متوسط الشهر نفسه منذ اكتمال الملء الرابع والأخير",
    },
  };

  function orderedForDrawing(series) {
    return [...series].sort((a, b) => a.year - b.year);
  }

  function orderedForLegend(series) {
    return [...series].sort((a, b) => b.year - a.year);
  }

  function visibleSeries(series, mode, hiddenYears) {
    const hidden = hiddenYears || new Set();
    const newest = orderedForLegend(series);
    const selected = mode === "all" ? newest : newest.slice(0, Number(mode));
    return selected.filter((item) => !hidden.has(item.year));
  }

  function splitAtMissing(values) {
    const segments = [];
    let current = [];
    values.forEach((value, index) => {
      if (value == null) {
        if (current.length) segments.push(current);
        current = [];
      } else {
        current.push({ month: index + 1, value });
      }
    });
    if (current.length) segments.push(current);
    return segments;
  }

  function splitYearPoints(points) {
    const segments = [];
    let current = [];
    points.forEach((point) => {
      if (point.value == null) {
        if (current.length) segments.push(current);
        current = [];
      } else {
        current.push(point);
      }
    });
    if (current.length) segments.push(current);
    return segments;
  }

  function sameMonthPoints(series, selectedMonth, options = {}) {
    const month = Number(selectedMonth);
    const dateKey = options.dateKey || "date";
    const valueKey = options.valueKey || "value";
    if (!Array.isArray(series) || !series.length || !Number.isInteger(month) || month < 1 || month > 12) {
      return [];
    }

    const dated = series.map((row) => {
      const date = String(row?.[dateKey] || "");
      const match = date.match(/^(\d{4})-(\d{2})/);
      if (!match) return null;
      return { row, year: Number(match[1]), month: Number(match[2]) };
    }).filter(Boolean);
    if (!dated.length) return [];

    const firstYear = Math.min(...dated.map((item) => item.year));
    const lastYear = Math.max(...dated.map((item) => item.year));
    const selectedByYear = new Map();
    dated.forEach((item) => {
      if (item.month === month) selectedByYear.set(item.year, item.row);
    });

    const points = [];
    for (let year = firstYear; year <= lastYear; year += 1) {
      const row = selectedByYear.get(year);
      points.push({
        ...(row || {}),
        year,
        selected_month: month,
        value: row?.[valueKey] == null ? null : Number(row[valueKey]),
      });
    }
    return points;
  }

  function yearAxisTicks(firstYear, lastYear, maximumTicks = 10) {
    const first = Number(firstYear);
    const last = Number(lastYear);
    if (!Number.isInteger(first) || !Number.isInteger(last) || last < first) return [];
    const span = last - first;
    const candidates = [1, 2, 5, 10, 20, 50, 100];
    const interval = candidates.find((candidate) => span / candidate <= maximumTicks) || 100;
    const start = span === 0 ? first : Math.ceil(first / interval) * interval;
    const ticks = [];
    for (let year = start; year <= last; year += interval) ticks.push(year);
    if (!ticks.length || ticks[0] !== first) ticks.unshift(first);
    if (ticks[ticks.length - 1] !== last) ticks.push(last);
    return [...new Set(ticks)];
  }

  function comparisonLabel(key, method, language) {
    const lang = language === "ar" ? "ar" : "en";
    if (key === "same_month_reference_average" && method === "same_month_since_reference_date") {
      return LABELS.gerd_reference_average[lang];
    }
    return LABELS[key][lang];
  }

  function availabilityText(observationCount, expectedCount, language) {
    if (expectedCount == null) {
      return language === "ar"
        ? `عدد المشاهدات: ${observationCount}`
        : `${observationCount} observations available`;
    }
    if (expectedCount === 1) {
      if (language === "ar") return observationCount === 1 ? "مشاهدة مرجعية واحدة" : "المشاهدة المرجعية غير متاحة";
      return observationCount === 1 ? "1 reference observation" : "Reference observation unavailable";
    }
    return language === "ar"
      ? `متاح ${observationCount} أعوام من أصل ${expectedCount}`
      : `${observationCount} of ${expectedCount} years available`;
  }

  function directionText(change, language) {
    if (change == null) return { arrow: "—", text: language === "ar" ? "غير متاح" : "Unavailable" };
    if (change > 0) return { arrow: "↑", text: language === "ar" ? "زيادة" : "Increase" };
    if (change < 0) return { arrow: "↓", text: language === "ar" ? "انخفاض" : "Decrease" };
    return { arrow: "→", text: language === "ar" ? "دون تغير" : "No change" };
  }

  function timeAxisTicks(startValue, endValue, language, maximumTicks = 8) {
    const start = new Date(startValue);
    const end = new Date(endValue);
    if (!Number.isFinite(start.getTime()) || !Number.isFinite(end.getTime()) || end < start) return [];

    const lang = language === "ar" ? "ar" : "en";
    const spanMonths = Math.max(
      0,
      (end.getUTCFullYear() - start.getUTCFullYear()) * 12
        + end.getUTCMonth() - start.getUTCMonth()
        + (end.getUTCDate() - start.getUTCDate()) / 31,
    );
    let intervalMonths;
    if (spanMonths <= 14) intervalMonths = 2;
    else if (spanMonths <= 30) intervalMonths = 3;
    else if (spanMonths <= 72) intervalMonths = 12;
    else {
      const spanYears = spanMonths / 12;
      const candidates = [1, 2, 5, 10, 20, 50, 100];
      const intervalYears = candidates.find((candidate) => spanYears / candidate <= maximumTicks) || 100;
      intervalMonths = intervalYears * 12;
    }

    let cursor;
    if (intervalMonths >= 12) {
      let year = start.getUTCFullYear();
      if (start.getUTCMonth() > 0 || start.getUTCDate() > 1) year += 1;
      const intervalYears = intervalMonths / 12;
      if (spanMonths > 72) year = Math.ceil(year / intervalYears) * intervalYears;
      cursor = new Date(Date.UTC(year, 0, 1));
    } else {
      cursor = new Date(Date.UTC(start.getUTCFullYear(), start.getUTCMonth(), 1));
      if (cursor < start) cursor.setUTCMonth(cursor.getUTCMonth() + 1);
      const remainder = cursor.getUTCMonth() % intervalMonths;
      if (remainder) cursor.setUTCMonth(cursor.getUTCMonth() + intervalMonths - remainder);
    }

    const ticks = [];
    while (cursor <= end && ticks.length <= maximumTicks + 1) {
      ticks.push({ value: cursor.getTime(), year: cursor.getUTCFullYear(), month: cursor.getUTCMonth() + 1 });
      cursor = new Date(cursor.getTime());
      cursor.setUTCMonth(cursor.getUTCMonth() + intervalMonths);
    }
    if (!ticks.length) {
      ticks.push({ value: start.getTime(), year: start.getUTCFullYear(), month: start.getUTCMonth() + 1 });
    }
    return ticks.map((tick, index) => ({
      ...tick,
      label: intervalMonths < 12
        ? `${MONTHS[lang][tick.month - 1]}${index === 0 || tick.month === 1 ? ` ${tick.year}` : ""}`
        : String(tick.year),
      granularity: spanMonths <= 14 ? "bimonthly" : spanMonths <= 30 ? "quarterly" : "yearly",
    }));
  }

  return {
    MONTHS,
    LABELS,
    orderedForDrawing,
    orderedForLegend,
    visibleSeries,
    splitAtMissing,
    splitYearPoints,
    sameMonthPoints,
    yearAxisTicks,
    comparisonLabel,
    availabilityText,
    directionText,
    timeAxisTicks,
  };
});
