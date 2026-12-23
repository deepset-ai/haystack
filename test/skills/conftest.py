# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

# The scripts of the migration skill import each other by name, as they do from the folder of the skill. With that
# folder on the path, the tests import them the same way.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "langchain-to-haystack" / "scripts"))
