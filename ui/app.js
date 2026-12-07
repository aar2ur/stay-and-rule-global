export default function ({ parentElement, data, setTriggerValue }) {
  const ui = parentElement.querySelector(".stay-rule");
  const tabs = [...ui.querySelectorAll("[data-tab]")];
  const panels = [...ui.querySelectorAll("[data-panel]")];
  const forms = [...ui.querySelectorAll("[data-form]")];
  const controller = new AbortController();
  const timers = new Set();
  const translations = {
    en: { tab_price:"Accommodation estimate",tab_review:"Review sentiment",tab_rag:"Travel & Regulations",tab_combined:"Combined assistant",country:"Country",destination:"Destination",hotel:"Hotel type",check_in:"Check-in date",check_out:"Check-out date",lead:"Booking lead time (days)",week_nights:"Week nights",weekend_nights:"Weekend nights",meal:"Meal plan",adults:"Adults",children:"Children",babies:"Babies",guests:"Guests",nights:"Nights",citizenship:"Citizenship",passport:"Passport type",purpose:"Purpose",answer_language:"Answer language",travel_date:"Travel date (optional)",travel_question:"Travel question",regulatory_question:"Regulatory question",review_label:"Hotel review in English",estimate_button:"Estimate accommodation",guidance_button:"Get grounded guidance",combined_button:"Run combined assistant",nightly:"Nightly estimate",total:"Total stay estimate",base:"Portugal baseline",factor:"Country adjustment factor",price_disclaimer:"Historical educational estimate in EUR, not a live hotel quote.",extrapolation:"Some inputs are outside the training range; reliability may be lower.",coverage_note:"The list is a convenience selector; verified RAG coverage depends on destination and evidence.",scope_note:"RAG scope: ordinary passports and tourism only. Unsupported profiles are clarified or declined.",accommodation:"Accommodation estimate",guidance:"Regulatory guidance",calculation:"How is this price calculated?",calculation_explanation:"The model predicts a historical Portuguese hotel ADR and applies a country-specific price-level adjustment. This is not feature-level attribution or a live internationally validated price.",automatic_lead:"Automatic from today",stay_summary:(n,w,e,l)=>`${n} nights · ${w} week nights · ${e} weekend nights · lead time ${l} days`,date_error:"Check-out must be later than check-in.",lead_error:"Enter a whole-number booking lead time from 0 to 709 days." },
    ru: { tab_price:"Оценка проживания",tab_review:"Тональность отзыва",tab_rag:"Правила поездки",tab_combined:"Комбинированный помощник",country:"Страна",destination:"Направление",hotel:"Тип отеля",check_in:"Дата заезда",check_out:"Дата выезда",lead:"За сколько дней до заезда бронируете",week_nights:"Будние ночи",weekend_nights:"Выходные ночи",meal:"Питание",adults:"Взрослые",children:"Дети",babies:"Младенцы",guests:"Гости",nights:"Ночи",citizenship:"Гражданство",passport:"Тип паспорта",purpose:"Цель поездки",answer_language:"Язык ответа",travel_date:"Дата поездки (необязательно)",travel_question:"Вопрос о поездке",regulatory_question:"Вопрос о правилах",review_label:"Отзыв об отеле на английском",estimate_button:"Оценить проживание",guidance_button:"Получить ответ по источникам",combined_button:"Запустить помощника",nightly:"Оценка за ночь",total:"Итоговая стоимость проживания",base:"База Португалии",factor:"Коэффициент корректировки страны",price_disclaimer:"Историческая учебная оценка в EUR, не текущая цена отеля.",extrapolation:"Часть параметров вне диапазона обучения; надёжность может быть ниже.",coverage_note:"Список является удобным выбором; подтверждённое покрытие RAG зависит от страны и источников.",scope_note:"Область RAG: обычные паспорта и туризм. Для неподдерживаемых профилей запрашивается уточнение или отказ.",accommodation:"Оценка проживания",guidance:"Регуляторная справка",calculation:"Как рассчитана стоимость?",calculation_explanation:"Модель прогнозирует исторический ADR португальского отеля и применяет корректировку уровня цен страны. Это не атрибуция признаков и не международно подтверждённая текущая цена.",automatic_lead:"Рассчитать от сегодняшней даты",stay_summary:(n,w,e,l)=>`${n} ноч. · будни: ${w} · выходные: ${e} · до заезда: ${l} дн.`,date_error:"Дата выезда должна быть позже даты заезда.",lead_error:"Введите целое число от 0 до 709 дней." }
  };
  const temporalLabels = {
    en: {travelEnd:"Travel end date (optional)", travel:"Requested travel dates", noDate:"Not specified",
      review:"Evidence review dates", applicable:"Applicable guidance", last_known:"Last-known guidance",
      priceUnavailable:"Regulatory guidance is still available without an accommodation estimate.",
      visa_required:"Visa required", visa_not_required:"Visa not required for qualifying stays", conditional:"Conditional",
      insufficient_evidence:"Insufficient evidence for a visa determination"},
    ru: {travelEnd:"Дата окончания поездки (необязательно)", travel:"Выбранные даты поездки", noDate:"Не указаны",
      review:"Даты проверки источников", applicable:"Применимые правила", last_known:"Последние проверенные правила",
      priceUnavailable:"Правила поездки можно проверить и без расчёта проживания.",
      visa_required:"Виза требуется", visa_not_required:"Виза не нужна при соблюдении условий", conditional:"Зависит от условий",
      insufficient_evidence:"Недостаточно данных для вывода о визе"}
  };
  translations.en.travel_end = temporalLabels.en.travelEnd;
  translations.ru.travel_end = temporalLabels.ru.travelEnd;
  translations.en.gemini_privacy = "Free-form questions, trip dates and personal inputs stay on the app server. Only approved demonstration inputs and evidence may be sent to Gemini.";
  translations.ru.gemini_privacy = "Свободные вопросы, даты поездки и личные данные остаются на сервере приложения. Gemini может получать только утверждённые демонстрационные запросы и источники.";
  translations.en.travel_duration = "Travel duration in days (optional)";
  translations.ru.travel_duration = "Длительность поездки в днях (необязательно)";
  const reviewLabels = {
    en: {
      review_back: "Back", review_next: "Next", review_finish: "Finish & Analyze", review_reset: "Start New Analysis",
      review_results: "Sentiment results", review_individual: "Individual reviews",
      review_sample: "This score describes only the submitted review sample, not an official hotel rating.",
      progress: (n) => `Review ${n} of 10`, total: "Submitted", accepted: "Classified", rejected: "Rejected",
      positive: "Positive", neutral: "Neutral", negative: "Negative", score: "Overall Sentiment Score",
      insufficient: "Insufficient evidence: no reviews could be classified.", confidence: "Model confidence",
      empty: "No analyzable text remains after cleaning.", unsupported_language: "Unsupported language. Enter a review in English.",
      low: "Confidence is below the model threshold.", features: "Too few recognized terms to classify the review.",
      input: "Enter between 1 and 10 reviews. Fill in the current review and any blank saved entries.",
      model: "The sentiment model is unavailable. Check the local artifact and environment."
    },
    ru: {
      review_back: "Назад", review_next: "Далее", review_finish: "Завершить и проанализировать", review_reset: "Начать новый анализ",
      review_results: "Результаты анализа тональности", review_individual: "Отдельные отзывы",
      review_sample: "Оценка описывает только выборку отправленных отзывов и не является официальным рейтингом отеля.",
      progress: (n) => `Отзыв ${n} из 10`, total: "Отправлено", accepted: "Классифицировано", rejected: "Отклонено",
      positive: "Положительный", neutral: "Нейтральный", negative: "Негативный", score: "Общая оценка тональности",
      insufficient: "Недостаточно данных: ни один отзыв не удалось классифицировать.", confidence: "Уверенность модели",
      empty: "После очистки не осталось текста для анализа.", unsupported_language: "Язык не поддерживается. Введите отзыв на английском.",
      low: "Уверенность ниже порога модели.", features: "Слишком мало распознанных слов для классификации.",
      input: "Введите от 1 до 10 отзывов. Заполните текущий отзыв и пустые сохранённые поля.",
      model: "Модель тональности недоступна. Проверьте локальный артефакт и окружение."
    }
  };
  Object.assign(translations.en, reviewLabels.en);
  Object.assign(translations.ru, reviewLabels.ru);
  const reviewForm = forms.find((form) => form.dataset.form === "review");
  const reviewInput = reviewForm?.elements?.review;
  const reviewState = reviewInput ? (reviewForm.reviewState ??= { index: 0, drafts: [] }) : null;
  const statuses = { en:{answered:"Grounded answer",clarification_required:"More information is required",insufficient_evidence:"Reliable evidence is insufficient",unsupported_profile:"This traveler profile is not supported",service_error:"Guidance service is unavailable"}, ru:{answered:"Ответ по официальным источникам",clarification_required:"Нужно уточнить данные",insufficient_evidence:"Надёжных подтверждений недостаточно",unsupported_profile:"Профиль путешественника не поддерживается",service_error:"Сервис справки недоступен"} };
  const optionLabels = {
    country: { en: { Portugal:"Portugal", Kyrgyzstan:"Kyrgyzstan", Turkey:"Türkiye", France:"France", Thailand:"Thailand" }, ru: { Portugal:"Португалия", Kyrgyzstan:"Кыргызстан", Turkey:"Турция", France:"Франция", Thailand:"Таиланд" } },
    hotel: { en: { "City Hotel":"City Hotel", "Resort Hotel":"Resort Hotel" }, ru: { "City Hotel":"Городской отель", "Resort Hotel":"Курортный отель" } },
    meal: { en: { BB:"Breakfast", HB:"Half board", FB:"Full board", SC:"Self catering", Undefined:"Not specified" }, ru: { BB:"Завтрак", HB:"Полупансион", FB:"Полный пансион", SC:"Без питания", Undefined:"Не указано" } },
    citizenship: { en: { USA:"United States", GBR:"United Kingdom", CAN:"Canada", AUS:"Australia", PRT:"Portugal", FRA:"France", DEU:"Germany", ESP:"Spain", ITA:"Italy", NLD:"Netherlands", POL:"Poland", TUR:"Türkiye", KGZ:"Kyrgyzstan", KAZ:"Kazakhstan", UZB:"Uzbekistan", CHN:"China", JPN:"Japan", KOR:"South Korea", IND:"India", ISR:"Israel", THA:"Thailand", ARE:"United Arab Emirates", SAU:"Saudi Arabia", BRA:"Brazil", MEX:"Mexico" }, ru: { USA:"США", GBR:"Великобритания", CAN:"Канада", AUS:"Австралия", PRT:"Португалия", FRA:"Франция", DEU:"Германия", ESP:"Испания", ITA:"Италия", NLD:"Нидерланды", POL:"Польша", TUR:"Турция", KGZ:"Кыргызстан", KAZ:"Казахстан", UZB:"Узбекистан", CHN:"Китай", JPN:"Япония", KOR:"Южная Корея", IND:"Индия", ISR:"Израиль", THA:"Таиланд", ARE:"ОАЭ", SAU:"Саудовская Аравия", BRA:"Бразилия", MEX:"Мексика" } },
    passport_type: { en: { ordinary:"Ordinary passport", diplomatic:"Diplomatic passport" }, ru: { ordinary:"Обычный паспорт", diplomatic:"Дипломатический паспорт" } },
    purpose: { en: { tourism:"Tourism", work:"Work" }, ru: { tourism:"Туризм", work:"Работа" } },
    language: { en: { en:"English", ru:"Русский" }, ru: { en:"Английский", ru:"Русский" } }
  };
  const result = (name) => ui.querySelector(`[data-result="${name}"]`);
  const setText = (name, value) => { const el=result(name); if(el) el.textContent=value ?? ""; };
  const showMessage = (name, message, level) => { const el=result(name); if(!el)return; el.hidden=!message; el.textContent=message||""; if(level) el.dataset.level=level; };
  const currentResponse = (kind) => { const latest=forms.find((f)=>f.dataset.form===kind)?.dataset.latestRequest; return !latest || data?.[kind]?.request_id===latest ? data?.[kind] : undefined; };
  const localDate = (value) => { if(!/^\d{4}-\d{2}-\d{2}$/.test(value||"")) return null; const [y,m,d]=value.split("-").map(Number); const candidate=new Date(y,m-1,d); return candidate.getFullYear()===y&&candidate.getMonth()===m-1&&candidate.getDate()===d?{y,m,d}:null; };
  const dayNumber = (d) => Date.UTC(d.y,d.m-1,d.d);
  const dateDiff = (a,b) => Math.round((dayNumber(b)-dayNumber(a))/86400000);
  const todayLocal = () => { const now=new Date(); return {y:now.getFullYear(),m:now.getMonth()+1,d:now.getDate()}; };
  const deriveStay = (form) => { const ci=form.elements?.check_in_date?.value, co=form.elements?.check_out_date?.value; const start=localDate(ci), end=localDate(co); if(!start||!end||dateDiff(start,end)<=0) return {error:true}; const total=dateDiff(start,end); let weekend=0; for(let i=0;i<total;i++){ const d=new Date(start.y,start.m-1,start.d+i); if(d.getDay()===0||d.getDay()===6) weekend++; } const override=form.elements?.lead_time_override?.value?.trim()||""; const lead=override===""?dateDiff(todayLocal(),start):Number(override); const error=!Number.isInteger(lead)||lead<0||lead>709?"lead":null; return {error,checkIn:ci,checkOut:co,total,weekend,weekday:total-weekend,lead,override}; };
  const summaryText = (form, derived) => { const language=ui.dataset.language||"en", t=translations[language]; const el=ui.querySelector(`[data-stay-summary="${form.dataset.form}"]`); if(!el)return; el.dataset.level=derived.error?"error":""; el.textContent=derived.error===true?t.date_error:derived.error=== "lead"?(form.dataset.form==="combined"?temporalLabels[language].priceUnavailable+" "+t.lead_error:t.lead_error):t.stay_summary(derived.total,derived.weekday,derived.weekend,derived.lead); };
  const syncStay = (form) => { if(!form.elements?.check_in_date)return null; const derived=deriveStay(form); summaryText(form,derived); return derived; };
  const buildPayload = (form) => { const fields=Object.fromEntries(new FormData(form)); if(!form.elements?.check_in_date)return fields; const derived=syncStay(form); if(derived.error && !(derived.error==="lead" && form.dataset.form==="combined")) throw new Error(derived.error===true?"date":"lead"); fields.arrival_date=derived.checkIn; fields.check_in_date=derived.checkIn; fields.check_out_date=derived.checkOut; fields.lead_time=String(derived.lead); fields.stays_in_week_nights=String(derived.weekday); fields.stays_in_weekend_nights=String(derived.weekend); return fields; };
  const setLanguage = (language) => { ui.dataset.language=language; const t=translations[language]; for(const el of ui.querySelectorAll("[data-i18n]")){ const value=t[el.dataset.i18n]; if(value){const text=[...el.childNodes].find((n)=>n.nodeType===Node.TEXT_NODE);if(text)text.nodeValue=value;else el.textContent=value;} } for(const el of ui.querySelectorAll("[data-i18n-label]")){const value=t[el.dataset.i18nLabel];if(value){const text=[...el.childNodes].find((n)=>n.nodeType===Node.TEXT_NODE);if(text)text.nodeValue=value;}} ui.querySelectorAll("select").forEach((select)=>{const map=optionLabels[select.name];if(!map)return;[...select.options].forEach((option)=>{const label=map[language]?.[option.value];if(label)option.textContent=select.name==="citizenship"?`${label} (${option.value})`:label;});}); ui.querySelectorAll('input[name="lead_time_override"]').forEach((el)=>el.placeholder=t.automatic_lead); ui.querySelectorAll('textarea[name="question"]').forEach((el)=>el.placeholder=language==="ru"?"Какое правило въезда нужно проверить?":"What entry rule should I check?"); ui.querySelectorAll('textarea[name="review"]').forEach((el)=>el.placeholder=language==="ru"?"Введите отзыв на английском языке":"Enter an English hotel review"); ui.querySelectorAll(".language-button").forEach((el)=>el.classList.toggle("is-active",el.dataset.language===language)); forms.forEach(syncStay); renderExisting(language); };
  const renderCitations=(container,items)=>{if(!container||typeof container.replaceChildren!=="function")return;container.replaceChildren();(items||[]).forEach((item)=>{const p=document.createElement("p"),a=document.createElement("a");a.href=item.source_url||"#";a.target="_blank";a.rel="noopener noreferrer";a.textContent=`${item.id}: ${item.title||"Official source"}`;p.append(a);if(item.supporting_excerpt){const e=document.createElement("span");e.textContent=` — ${item.supporting_excerpt}`;p.append(e);}container.append(p);});};
  const renderRegulation = (prefix, guidance, language) => {
    const labels = temporalLabels[language];
    const dates = [guidance?.travel_start_date, guidance?.travel_end_date].filter(Boolean);
    const review = guidance?.evidence_review_dates || [];
    const metadata = guidance ? [labels[guidance.guidance_mode],
      guidance.answer_method === "deterministic"
        ? (language === "ru" ? "Ответ по проверенным источникам, без генерации" : "Reviewed evidence, no LLM generation") : "",
      guidance.answer_method === "generated"
        ? (language === "ru" ? "Ответ сгенерирован по источникам" : "AI-generated from cited evidence") : "",
      guidance.guidance_mode === "last_known" ? "" : labels[guidance.visa_outcome],
      labels.travel + ": " + (dates.join(" — ") || labels.noDate),
      review.length ? labels.review + ": " + review.join(", ") : ""].filter(Boolean).join(" · ") : "";
    showMessage(prefix+"-temporal", guidance?.temporal_warning, "warning");
    showMessage(prefix+"-metadata", metadata);
    renderCitations(result(prefix+"-citations"), guidance?.citations);
    setText(prefix+"-limitations", (guidance?.applicable_limitations || [])
      .map((item) => (item.conditions || []).join("; ")).join("\n"));
  };
  const renderPrice=(price,language)=>{const t=translations[language],money=new Intl.NumberFormat(language==="ru"?"ru-RU":"en-IE",{style:"currency",currency:"EUR",minimumFractionDigits:2}),number=new Intl.NumberFormat(language==="ru"?"ru-RU":"en",{maximumFractionDigits:3,minimumFractionDigits:3});result("price-card").hidden=!price||Boolean(price.error);showMessage("price-message",price?.error,"error");if(!price||price.error)return;setText("country",optionLabels.country[language]?.[price.country]||price.country);setText("adjusted",money.format(price.adjusted_adr));setText("total",money.format(price.total_adr));setText("check-in",price.check_in_date);setText("check-out",price.check_out_date);setText("nights",price.nights);setText("guests",price.guests);setText("hotel",optionLabels.hotel[language]?.[price.hotel]||price.hotel);setText("meal",optionLabels.meal[language]?.[price.meal]||price.meal);setText("base",money.format(price.base_adr));setText("factor",number.format(price.factor));result("extrapolation").hidden=!price.extrapolation;};
  const syncReview = (language) => {
    if (!reviewState) return;
    const pending = Boolean(reviewForm.dataset.pending);
    const completed = Boolean(currentResponse("review")?.reviews);
    setText("review-progress", reviewLabels[language].progress(reviewState.index + 1));
    reviewInput.readOnly = pending;
    reviewForm.querySelector("[data-review-back]").disabled = pending || reviewState.index === 0;
    reviewForm.querySelector("[data-review-next]").disabled = pending || reviewState.index === 9;
    reviewForm.querySelector("[data-review-reset]").disabled = pending;
    reviewForm.querySelector("button[type=submit]").disabled = pending || completed;
  };
  const renderReview = (language) => {
    if (!result("review-card")) return;
    const batch = currentResponse("review");
    const labels = reviewLabels[language];
    const ready = Boolean(batch?.reviews);
    result("review-card").hidden = !ready;
    showMessage("review-message", batch?.error_type ? labels[batch.error_type] : batch?.error, "error");
    syncReview(language);
    if (!ready) return;

    const format = new Intl.NumberFormat(language, { maximumFractionDigits: 1 });
    const percentage = new Intl.NumberFormat(language, { style: "percent", maximumFractionDigits: 1 });
    const labelsInOrder = ["positive", "neutral", "negative"];
    setText("review-totals", `${labels.total}: ${batch.total} · ${labels.accepted}: ${batch.accepted} · ${labels.rejected}: ${batch.rejected}`);
    setText("review-score", batch.score === null ? labels.insufficient : `${labels.score}: ${format.format(batch.score)} / 100`);
    result("review-distribution").hidden = !batch.accepted;

    const legend = result("review-legend");
    legend.replaceChildren();
    labelsInOrder.forEach((label) => {
      const share = batch.percentages[label];
      result("review-" + label).style.width = `${share ?? 0}%`;
      const entry = document.createElement("li");
      entry.className = "sentiment-" + label;
      entry.textContent = `${labels[label]}: ${batch.counts[label]}${share === null ? "" : ` (${percentage.format(share / 100)})`}`;
      legend.append(entry);
    });

    const items = result("review-items");
    items.replaceChildren();
    batch.reviews.forEach((review) => {
      const entry = document.createElement("li");
      const outcome = review.status === "ok" ? labels[review.label]
        : review.status === "uncertain" ? (review.confidence === null ? labels.features : labels.low) : labels[review.status];
      if (review.status === "ok") entry.className = "sentiment-" + review.label;
      const confidence = review.confidence === null ? "" : ` · ${labels.confidence}: ${percentage.format(review.confidence)}`;
      entry.textContent = outcome + confidence;
      items.append(entry);
    });
  };
  if (reviewState) {
    const listen = (element, type, handler) => element.addEventListener(type, handler, { signal: controller.signal });
    const move = (offset) => {
      if (reviewForm.dataset.pending) return;
      if (offset > 0 && !reviewInput.value.trim()) {
        showMessage("review-message", reviewLabels[ui.dataset.language].input, "error");
        reviewInput.focus();
        return;
      }
      const target = reviewState.index + offset;
      if (target < 0 || target > 9) return;
      reviewState.index = target;
      reviewInput.value = reviewState.drafts[target] ?? "";
      syncReview(ui.dataset.language);
      showMessage("review-message", "");
      reviewInput.focus();
    };
    reviewInput.value = reviewState.drafts[reviewState.index] ?? "";
    listen(reviewInput, "input", () => {
      if (reviewInput.value.trim() || reviewState.index < reviewState.drafts.length) {
        reviewState.drafts[reviewState.index] = reviewInput.value;
      }
      reviewForm.dataset.latestRequest = "draft";
      renderReview(ui.dataset.language);
    });
    listen(reviewForm.querySelector("[data-review-back]"), "click", () => move(-1));
    listen(reviewForm.querySelector("[data-review-next]"), "click", () => move(1));
    listen(reviewForm.querySelector("[data-review-reset]"), "click", () => {
      if (reviewForm.dataset.pending) return;
      reviewState.index = 0;
      reviewState.drafts = [];
      reviewInput.value = "";
      reviewForm.dataset.latestRequest = "draft";
      renderReview(ui.dataset.language);
      reviewInput.focus();
    });
  }
  const renderExisting=(language)=>{const price=currentResponse("price");renderPrice(price,language);renderReview(language);const rag=currentResponse("rag");result("rag-card").hidden=!rag;showMessage("rag-message",rag?.status==="service_error"?statuses[language].service_error:"","error");if(rag){setText("rag-status",statuses[language][rag.status]||rag.status);setText("rag-answer",rag.answer||"");renderRegulation("rag",rag,language);}const combined=currentResponse("combined");result("combined-card").hidden=!combined;showMessage("combined-message",combined?.price?.error||(combined?.rag?.status==="service_error"?statuses[language].service_error:""),"error");if(combined){const p=combined.price||{},money=new Intl.NumberFormat(language==="ru"?"ru-RU":"en-IE",{style:"currency",currency:"EUR",minimumFractionDigits:2}),country=optionLabels.country[language]?.[p.country]||p.country;setText("combined-price",p.error?p.error:p.country?`${country}: ${money.format(p.adjusted_adr)} ${language==="ru"?"за ночь":"per night"}; ${money.format(p.total_adr)} ${language==="ru"?"всего":"total"} (${p.nights} ${language==="ru"?"ноч.":"nights"}), ${language==="ru"?"историческая оценка":"historical estimate"}`:"Accommodation estimate unavailable.");setText("combined-check-in",p.check_in_date);setText("combined-check-out",p.check_out_date);setText("combined-nights",p.nights);setText("combined-guests",p.guests);setText("combined-base",p.base_adr?money.format(p.base_adr):"");setText("combined-factor",p.factor?String(p.factor):"");setText("combined-rag",combined.rag?.answer||statuses[language].service_error);renderRegulation("combined",combined.rag,language);}}
  ui.querySelectorAll(".language-button").forEach((button)=>button.addEventListener("click",()=>setLanguage(button.dataset.language),{signal:controller.signal}));
  function selectTab(selected,focus=false){tabs.forEach((tab)=>{const active=tab===selected;tab.setAttribute("aria-selected",String(active));tab.tabIndex=active?0:-1;});panels.forEach((panel)=>{panel.hidden=panel.dataset.panel!==selected.dataset.tab;});if(focus)selected.focus();}
  tabs.forEach((tab,index)=>{tab.addEventListener("click",()=>selectTab(tab),{signal:controller.signal});tab.addEventListener("keydown",(event)=>{const next={ArrowRight:(index+1)%tabs.length,ArrowLeft:(index+tabs.length-1)%tabs.length,Home:0,End:tabs.length-1}[event.key];if(next===undefined)return;event.preventDefault();selectTab(tabs[next],true);},{signal:controller.signal});});
  forms.forEach((form)=>{const kind=form.dataset.form;form.querySelectorAll?.('input[name="check_in_date"],input[name="check_out_date"],input[name="lead_time_override"]').forEach((input)=>input.addEventListener("input",()=>syncStay(form),{signal:controller.signal}));const button=form.querySelector("button[type=submit]");const release=()=>{delete form.dataset.pending;form.removeAttribute("aria-busy");if(button)button.disabled=false;if(kind==="review")syncReview(ui.dataset.language||"en");};const watch=(id)=>{const timer=setTimeout(()=>{if(form.dataset.pending!==id)return;release();showMessage(kind+"-message",ui.dataset.language==="ru"?"Ответ не получен. Повторите запрос.":"No response received. Please try again.","error");},kind==="rag"||kind==="combined"?120000:30000);timers.add(timer);};if(form.dataset.pending===data?.[kind]?.request_id)release();if(form.dataset.pending)watch(form.dataset.pending);form.addEventListener("submit",async(event)=>{event.preventDefault();if(form.dataset.pending)return;let fields;
    if(kind==="review" && reviewState){
      if(currentResponse("review")?.reviews)return;
      const drafts=reviewState.drafts;
      const blank=Array.from(drafts).findIndex((value)=>!value?.trim());
      if(!reviewInput.value.trim() || blank!==-1 || !drafts.length){
        showMessage("review-message",reviewLabels[ui.dataset.language].input,"error");
        reviewInput.focus();
        return;
      }
      fields={reviews:[...drafts]};
    }
    try{fields ??= buildPayload(form);}catch(error){showMessage(kind+"-message",error.message==="lead"?translations[ui.dataset.language].lead_error:translations[ui.dataset.language].date_error,"error");return;}const id=crypto.getRandomValues(new Uint32Array(2)).join("-");form.dataset.pending=id;form.dataset.latestRequest=id;form.setAttribute("aria-busy","true");if(button)button.disabled=true;if(kind==="review")syncReview(ui.dataset.language);watch(id);try{await setTriggerValue("submit",{id,kind,fields});}catch{if(form.dataset.pending===id){release();showMessage(kind+"-message",ui.dataset.language==="ru"?"Не удалось отправить запрос.":"Could not submit the request.","error");}}},{signal:controller.signal});});
  const normalizeRenderedLabels = () => {
    ui.querySelectorAll(".stay-summary,[data-result=\"combined-price\"]").forEach((el) => { el.textContent = el.textContent.replace(/\b1 nights\b/g, "1 night"); });
  };
  ui.querySelectorAll(".language-button").forEach((button) => button.addEventListener("click", () => queueMicrotask(normalizeRenderedLabels), { signal: controller.signal }));
  setLanguage(ui.dataset.language||"en");
  normalizeRenderedLabels();
  return ()=>{controller.abort();for(const timer of timers)clearTimeout(timer);};
}
