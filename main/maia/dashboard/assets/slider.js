// Tooltip formatters for the time slicer (see dashboard/timeslider.py).
// Slider values are minutes since the Unix epoch, UTC.
window.dccFunctions = window.dccFunctions || {};

(function () {
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const pad = (n) => String(n).padStart(2, "0");

  // Daily bars: the date (UTC midnight)
  window.dccFunctions.maiaDay = function (value) {
    const d = new Date(value * 60000);
    return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  };

  // 30-minute bars: shown in Singapore time (UTC+8, no DST)
  window.dccFunctions.maiaSgt = function (value) {
    const d = new Date(value * 60000 + 8 * 3600000);
    return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  };
})();
