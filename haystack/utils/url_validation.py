# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from urllib.parse import urlparse


def is_valid_http_url(url: str) -> bool:
    """Check if a URL is a valid HTTP/HTTPS URL."""
    try:
        r = urlparse(url)
        _ = r.port
    except ValueError:
        return False
    return r.scheme in ("http", "https") and bool(r.hostname) and " " not in r.netloc
