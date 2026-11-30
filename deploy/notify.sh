#!/usr/bin/env bash
# notify.sh <event> <message>: pings HEALTHCHECK_URL (and/or mails ALERT_EMAIL) if set in env.
# URLs/addresses come from the environment only; never hard-coded.
ev="$1"; msg="${2:-}"
[ -n "${HEALTHCHECK_URL:-}" ] && curl -fsS -m 10 --retry 2 \
  --data-raw "yanakie-queue ${ev}: ${msg}" "${HEALTHCHECK_URL%/}$([ "$ev" = ok ] || echo /fail)" >/dev/null 2>&1
[ -n "${ALERT_EMAIL:-}" ] && command -v mail >/dev/null && \
  echo "${msg}" | mail -s "yanakie-queue ${ev}" "$ALERT_EMAIL"
exit 0
