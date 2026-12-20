"use strict";

const root = document.documentElement;
const body = document.body;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const themeButton = document.querySelector("#theme-toggle");

// 应用配色并更新切换按钮的说明。
function applyTheme(dark) {
  body.classList.toggle("dark-mode", dark);
  const label = dark ? "Switch to light theme" : "Switch to dark theme";
  themeButton.setAttribute("aria-label", label);
  themeButton.title = label;
}
applyTheme(localStorage.getItem("seats-theme") === "dark");
// 切换并记住用户选择的配色。
themeButton.addEventListener("click", () => {
  const dark = !body.classList.contains("dark-mode");
  applyTheme(dark);
  localStorage.setItem("seats-theme", dark ? "dark" : "light");
});

// 根据系统的减少动态效果设置控制页面动效。
function applyMotion() {
  root.classList.toggle("motion-paused", reducedMotion.matches);
}
applyMotion();
reducedMotion.addEventListener("change", applyMotion);

// 每组标签独立管理当前面板和动画期间的最后一次选择。
function initTabs(group) {
  const tabs = [...group.querySelectorAll('[role="tab"]')];
  const panels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));
  const vertical = group.querySelector('[role="tablist"]').getAttribute("aria-orientation") === "vertical";
  const slide = group.hasAttribute("data-slide-tabs");
  let current = tabs.findIndex((tab) => tab.getAttribute("aria-selected") === "true");
  let sliding = false;
  let queued = null;

  // 切换选中状态，滑动时暂时保留旧面板。
  function activate(index) {
    if (sliding) {
      queued = index;
      return;
    }
    if (index === current) return;

    const previous = panels[current];
    const panel = panels[index];
    const offset = index > current ? 100 : -100;
    current = index;
    tabs.forEach((tab, i) => {
      tab.setAttribute("aria-selected", String(i === current));
      tab.tabIndex = i === current ? 0 : -1;
    });
    panel.hidden = false;
    if (!slide || reducedMotion.matches) {
      previous.hidden = true;
      return;
    }

    sliding = true;
    previous.inert = true;
    previous.setAttribute("aria-hidden", "true");
    const timing = { duration: 800, easing: "cubic-bezier(0.65, 0, 0.35, 1)" };
    const outgoing = previous.animate(
      { transform: ["translateX(0)", `translateX(${-offset}%)`] },
      { ...timing, fill: "forwards" },
    );
    const incoming = panel.animate(
      { transform: [`translateX(${offset}%)`, "translateX(0)"] },
      timing,
    );

    // 动画结束后隐藏旧面板，再处理等待中的选择。
    incoming.onfinish = () => {
      previous.hidden = true;
      previous.inert = false;
      previous.removeAttribute("aria-hidden");
      outgoing.cancel();
      sliding = false;
      const next = queued;
      queued = null;
      if (next !== null) activate(next);
    };
  }

  const nextKey = vertical ? "ArrowDown" : "ArrowRight";
  const prevKey = vertical ? "ArrowUp" : "ArrowLeft";
  tabs.forEach((tab, index) => {
    // 点击时显示对应面板。
    tab.addEventListener("click", () => activate(index));
    // 支持方向键与首尾键浏览标签。
    tab.addEventListener("keydown", (event) => {
      let target;
      if (event.key === nextKey) target = (index + 1) % tabs.length;
      if (event.key === prevKey) target = (index - 1 + tabs.length) % tabs.length;
      if (event.key === "Home") target = 0;
      if (event.key === "End") target = tabs.length - 1;
      if (target === undefined) return;
      event.preventDefault();
      activate(target);
      tabs[target].focus();
    });
  });
}
document.querySelectorAll("[data-tabs]").forEach(initTabs);

// 只为尚未进入视口的内容添加一次渐入效果。
const revealObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.remove("pending");
        revealObserver.unobserve(entry.target);
      }
    });
  },
  { threshold: 0.08 },
);
document.querySelectorAll(".reveal").forEach((element) => {
  if (
    element.getBoundingClientRect().top > window.innerHeight &&
    !reducedMotion.matches
  ) {
    element.classList.add("pending");
    revealObserver.observe(element);
  }
});

const progress = document.querySelector(".reading-progress");
const navigation = [...document.querySelectorAll(".site-header nav a")];
// 更新阅读进度和当前章节导航。
function updateReadingPosition() {
  const range = root.scrollHeight - window.innerHeight;
  progress.style.width = `${range > 0 ? (window.scrollY / range) * 100 : 0}%`;
  let active = "";
  navigation.forEach((link) => {
    if (document.querySelector(link.hash).getBoundingClientRect().top <= 180)
      active = link.hash;
  });
  navigation.forEach((link) => {
    link.classList.toggle("active", link.hash === active);
    if (link.hash === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}
window.addEventListener("scroll", updateReadingPosition, { passive: true });
window.addEventListener("resize", updateReadingPosition);
updateReadingPosition();

const viewer = document.querySelector("#image-viewer");
const viewerImage = document.querySelector("#viewer-image");
let lastFigure;

document.querySelectorAll("[data-lightbox]").forEach((link) => {
  // 点击论文图片时铺满视口展示，保持原图比例。
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    lastFigure = link;
    viewerImage.alt = link.querySelector("img").alt;
    viewerImage.src = link.href;
    body.classList.add("modal-open");
    viewer.showModal();
  });
});
// 点击图片或任意空白区域即可关闭全屏展示。
viewer.addEventListener("click", () => viewer.close());
// 关闭后恢复页面滚动和原图片的键盘焦点。
viewer.addEventListener("close", () => {
  body.classList.remove("modal-open");
  lastFigure?.focus({ preventScroll: true });
});

// 复制论文引用，并在剪贴板不可用时显示真实状态。
document.querySelector("#copy-citation").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const status = document.querySelector("#copy-status");
  try {
    await navigator.clipboard.writeText(
      document.querySelector("#bibtex-content").textContent,
    );
    button.textContent = "Copied";
    status.textContent = "Citation copied to clipboard.";
    // 恢复复制按钮文字。
    setTimeout(() => {
      button.textContent = "Copy citation ⧉";
    }, 2000);
  } catch {
    status.textContent =
      "Clipboard unavailable. Select and copy the citation below.";
    button.textContent = "Select text to copy";
  }
});
