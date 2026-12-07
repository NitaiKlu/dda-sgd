// Math rendering (KaTeX) and the BibTeX copy button. Everything else on the page is static.
"use strict";
document.addEventListener("DOMContentLoaded", () => {
  if (window.renderMathInElement) {
    renderMathInElement(document.body, {
      delimiters: [{ left: "\\[", right: "\\]", display: true }, { left: "\\(", right: "\\)", display: false }],
      ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
      throwOnError: false,
    });
  }
  const frame = document.querySelector(".demo-frame");
  if (frame) {
    const fit = () => frame.style.setProperty("--demo-scale", (frame.clientWidth / 1440).toFixed(4));
    fit(); new ResizeObserver(fit).observe(frame);
  }
  for (const button of document.querySelectorAll(".copy")) {
    button.addEventListener("click", async () => {
      const text = document.getElementById(button.dataset.target).textContent;
      try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; }
      catch (e) { button.textContent = "Select and copy"; }
      setTimeout(() => (button.textContent = "Copy"), 1800);
    });
  }
});
