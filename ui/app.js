const currency = new Intl.NumberFormat("ru-RU", {
  style: "currency",
  currency: "EUR",
  minimumFractionDigits: 2,
});
const factor = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 3, minimumFractionDigits: 3 });
const percent = new Intl.NumberFormat("ru-RU", { style: "percent" });

export default function ({ parentElement, data, setTriggerValue }) {
  const ui = parentElement.querySelector(".stay-rule");
  const tabs = [...ui.querySelectorAll("[data-tab]")];
  const panels = [...ui.querySelectorAll("[data-panel]")];
  const forms = [...ui.querySelectorAll("[data-form]")];
  const controller = new AbortController();
  const timers = new Set();
  const currentResponse = (kind) => {
    const latest = forms.find((form) => form.dataset.form === kind)?.dataset.latestRequest;
    return !latest || data?.[kind]?.request_id === latest ? data?.[kind] : undefined;
  };

  const result = (name) => ui.querySelector('[data-result="' + name + '"]');
  const setText = (name, value) => {
    result(name).textContent = value;
  };
  const showMessage = (name, message, level) => {
    const element = result(name);
    element.hidden = !message;
    element.textContent = message || "";
    element.dataset.level = level;
  };

  function selectTab(selected, focus = false) {
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of panels) {
      panel.hidden = panel.dataset.panel !== selected.dataset.tab;
    }
    if (focus) selected.focus();
  }

  for (const [index, tab] of tabs.entries()) {
    tab.addEventListener("click", () => selectTab(tab), { signal: controller.signal });
    tab.addEventListener("keydown", (event) => {
      const targetIndex = {
        ArrowRight: (index + 1) % tabs.length,
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      }[event.key];
      if (targetIndex === undefined) return;
      event.preventDefault();
      selectTab(tabs[targetIndex], true);
    }, { signal: controller.signal });
  }

  const price = currentResponse("price");
  result("price-card").hidden = !price || Boolean(price.error);
  showMessage("price-message", price?.error, "error");
  if (price && !price.error) {
    setText("country", price.country);
    setText("adjusted", currency.format(price.adjusted_adr));
    setText("base", currency.format(price.base_adr));
    setText("factor", factor.format(price.factor));
    result("adjustment-note").hidden = !price.adjusted_country;
    result("extrapolation").hidden = !price.extrapolation;
  }

  const review = currentResponse("review");
  const reviewMessages = {
    empty: "Введите текст отзыва.",
    unsupported_language: "Текущая модель проверена на англоязычных отзывах. Введите отзыв на английском.",
    uncertain: "Недостаточно уверенности для оценки. Попробуйте более подробный отзыв.",
  };
  result("review-card").hidden = review?.status !== "ok";
  showMessage("review-message", review?.error || reviewMessages[review?.status],
    review?.error ? "error" : review?.status === "uncertain" ? "warning" : "info");
  if (review?.status === "ok") {
    setText("sentiment", review.label);
    setText("confidence", "Оценка уверенности модели — " + percent.format(review.confidence) + ".");
  }

  for (const form of forms) {
    const kind = form.dataset.form;
    const button = form.querySelector('button[type="submit"]');
    const release = () => {
      delete form.dataset.pending;
      form.removeAttribute("aria-busy");
      button.disabled = false;
    };
    const watchRequest = (id) => {
      const timer = setTimeout(() => {
        if (form.dataset.pending !== id) return;
        release();
        showMessage(kind + "-message", "Ответ не получен. Повторите запрос.", "error");
      }, 30000);
      timers.add(timer);
    };
    if (form.dataset.pending === data?.[kind]?.request_id) {
      release();
    }
    if (form.dataset.pending) watchRequest(form.dataset.pending);
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (form.dataset.pending) return;
      const id = crypto.getRandomValues(new Uint32Array(2)).join("-");
      form.dataset.pending = id;
      form.dataset.latestRequest = id;
      form.setAttribute("aria-busy", "true");
      button.disabled = true;
      watchRequest(id);
      try {
        await setTriggerValue("submit", { id, kind, fields: Object.fromEntries(new FormData(form)) });
      } catch {
        if (form.dataset.pending === id) {
          release();
          showMessage(kind + "-message", "Не удалось отправить запрос. Повторите попытку.", "error");
        }
      }
    }, { signal: controller.signal });
  }

  return () => {
    controller.abort();
    for (const timer of timers) clearTimeout(timer);
  };
}
