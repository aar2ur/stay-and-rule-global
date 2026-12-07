"""Reviewed EN/RU presentations of cloud facts; no model or external calls."""
from hashlib import sha256
import re

from rag.index import canonical
from rag.visa_guidance import CLOUD_RULE_HASHES, DETAILS


PASSPORT = (
    "For a short Schengen visit the passport generally must have been issued less than 10 years before entry and remain valid at least 3 months after intended departure. An emergency may justify waiving the remaining-validity condition; no exception is determined here.",
    "Для короткой поездки в Шенген паспорт обычно должен быть выдан менее 10 лет назад на дату въезда и действовать не менее 3 месяцев после планируемого выезда. При чрезвычайных обстоятельствах возможны исключения из требования об остаточном сроке действия; здесь они не определяются.",
)
STAY = (
    "Short visits share a Schengen-wide limit of 90 days in any rolling 180-day period. Count prior short stays across the area; periods authorised by a residence permit or long-stay visa are excluded. This does not calculate your personal allowance.",
    "Краткие поездки учитываются в общем лимите Шенгенской зоны: 90 дней в любом скользящем периоде из 180 дней. Учитывайте предыдущие краткие поездки по всей зоне; периоды по виду на жительство или долгосрочной визе не считаются. Личный остаток дней здесь не рассчитывается.",
)

# These digests bind local text to the indexed record, with the independent
# external-processing flag cleared. Neither index variant grants new rights.
RULES = {
    "fra-eu-passport": ("passport", "e1056de8ee4ad648665eb8f8adb430fb4b12bbdb410315104adc48ae910eecbf", PASSPORT),
    "prt-eu-passport": ("passport", "d882fc14152b57dc60a9eca939256246ba70c1a4e0f3ab649d251a83b6a740aa", PASSPORT),
    "fra-eu-stay": ("stay", "0a97f483d0824fbaf9aaab549780253cedce8220d2d3c68c607567553061d2cf", STAY),
    "prt-eu-stay": ("stay", "b7726e192a6eccbcff63e3f4245e35fa15fabd86f6201d7a369c867d8680309b", STAY),
    "kgz-fra-tourist-stay": ("stay", CLOUD_RULE_HASHES["kgz-fra-tourist-stay"], DETAILS["kgz_fra"]),
    "tur-tourism-visa-exemptions": ("stay", CLOUD_RULE_HASHES["tur-tourism-visa-exemptions"], DETAILS["tur"]),
    "tur-passport-general": ("passport", "404b7efe0cd9be21eceec357bc7dee063f4198e76b1bb9a9dcbe22a193e85fd7", (
        "Under the ordinary Turkish rule, passport validity must extend 60 days beyond the stay authorised by the visa or exemption, not merely the planned stay. The ministry separately recommends 6 months. Special document routes are not assessed here.",
        "По общему правилу Турции паспорт должен действовать на 60 дней дольше срока, разрешённого визой или безвизовым режимом, а не только планируемой поездки. Отдельная рекомендация министерства — 6 месяцев. Особые правила для отдельных документов здесь не оцениваются.",
    )),
    "fra-accommodation-entry": ("host_certificate", "7f8a4ea7bf52e56af18e30a99a19c156cce0d7258c31f5753351c4371ad9579c", (
        "For a private or family visit to France of no more than 3 months, the ordinary rule calls for an accommodation certificate signed by the host. It is not a blanket requirement for hotel guests. Statutory exceptions must be checked separately.",
        "Для частного или семейного визита во Францию до 3 месяцев по общему правилу нужна справка о проживании, подписанная принимающей стороной. Это не общее требование для гостей отелей. Исключения нужно проверять отдельно.",
    )),
    "tha-tm30-host": ("host_reporting", "dcc998169aa9e841fe19bd92bff94d0573d816018497ad216abf177adda1f187", (
        "When a visitor permitted temporary stay takes up accommodation in Thailand, the host or lodging operator must report it within 24 hours under Section 38. This is not a general filing duty for the tourist. Where there is no immigration office, the statute provides for reporting to local police.",
        "Если посетитель с разрешением на временное пребывание заселяется в Таиланде, принимающая сторона или оператор жилья должны сообщить об этом в течение 24 часов по статье 38. Это не общая обязанность туриста. Если иммиграционного офиса нет, закон предусматривает обращение в местную полицию.",
    )),
}

TOPICS = {
    "passport": r"passport.{0,30}(valid|expir|issu)|(?:valid|expir|issu)\w*.{0,30}passport|срок.{0,25}паспорт|паспорт.{0,25}(срок|действ|выдан|истека)",
    "stay": r"\b(?:90\D{0,8}180|short.stay limit|stay limit|how long.{0,30}(?:stay|visit)|(?:maximum|max)\w*.{0,20}(?:stay|days))\b|лимит.{0,28}(пребыв|дн)|предел.{0,28}(пребыв|дн)|сколько.{0,25}(?:дней|находиться|можно оста)|срок.{0,25}пребыв",
    "host_certificate": r"accommodation certificate|certificate.{0,20}(?:lodging|host)|attestation d.hébergement|(?:справк|сертификат|подтверждени).{0,30}(?:прожив|жиль)",
    "host_reporting": r"\btm\s*30\b|(?:host|hotel|landlord|lodging).{0,35}(?:report|notif|regist)|(?:report|notif|regist).{0,35}(?:host|hotel|landlord|accommodation)|(?:хозяин|отел|жиль|арендодател|принимающ).{0,35}(?:сообщ|уведом|регистр)|(?:сообщ|уведом|регистрац).{0,35}(?:хозяин|отел|жиль|принимающ)",
}
RECORD_TOPICS = {
    "passport": {"passport_validity"}, "stay": {"permitted_stay", "visa_exemptions"},
    "host_certificate": {"accommodation"}, "host_reporting": {"registration"},
}
# These requests need facts other than the general rule, even when a keyword matches.
DETAILS_REQUIRED = re.compile(
    r"\b(?:fees?|fines?|penalt\w*|apply|application|online|forms?|upload|website|steps|address|calculate|remaining)\b"
    r"|штраф|стоимост|пошлин|заявлен|пода(?:ть|ча|чи)|онлайн|адрес|рассчита|остаток",
    re.I,
)
PERSONAL_ACCOMMODATION = re.compile(
    r"\b(?:my|for me|do i|can i)\b|\bwhat proof\b|мо(?:й|я|ё|его|ей|ему)\b|мне\b|какое подтверждение",
    re.I,
)


def topic_for(question):
    matched = [topic for topic, pattern in TOPICS.items() if re.search(pattern, question, re.I)]
    return matched[0] if len(matched) == 1 and not DETAILS_REQUIRED.search(question) else None


def topical_record(record, topic):
    return bool(RECORD_TOPICS[topic].intersection(record["topics"]))


def render_rule(record, topic, language):
    rule = RULES.get(record["id"])
    local_record = dict(record, rights=dict(record["rights"], external_processing=False))
    if rule and topic == rule[0] and sha256(canonical(local_record).encode()).hexdigest() == rule[1]:
        return rule[2][language == "ru"]
    return None
