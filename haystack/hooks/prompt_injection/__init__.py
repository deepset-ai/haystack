# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from typing import TYPE_CHECKING

from lazy_imports import LazyImporter

_import_structure = {
    "hooks": ["DEFAULT_BLOCK_MESSAGE", "InjectionAction", "InjectionErrorAction", "PromptInjectionHook"],
    "types": ["PromptInjectionRouter"],
    "utils": ["get_message_texts", "route_prompt_injection"],
}

if TYPE_CHECKING:
    from .hooks import DEFAULT_BLOCK_MESSAGE as DEFAULT_BLOCK_MESSAGE
    from .hooks import InjectionAction as InjectionAction
    from .hooks import InjectionErrorAction as InjectionErrorAction
    from .hooks import PromptInjectionHook as PromptInjectionHook
    from .types import PromptInjectionRouter as PromptInjectionRouter
    from .utils import get_message_texts as get_message_texts
    from .utils import route_prompt_injection as route_prompt_injection
else:
    sys.modules[__name__] = LazyImporter(name=__name__, module_file=__file__, import_structure=_import_structure)
