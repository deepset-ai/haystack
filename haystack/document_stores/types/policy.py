# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from enum import Enum


class DuplicatePolicy(Enum):
    NONE = "none"
    SKIP = "skip"
    OVERWRITE = "overwrite"
    FAIL = "fail"

    @classmethod
    def coerce(cls, policy: "DuplicatePolicy | str") -> "DuplicatePolicy":
        """
        Normalize a duplicate policy given as a string to the corresponding `DuplicatePolicy`.

        Without this, a string such as `"fail"` never equals any `DuplicatePolicy` member, so
        document stores silently fall through to overwriting duplicates — the opposite of the
        requested policy. Surrounding whitespace and case are ignored, as string policies
        typically come from configuration files.
        """
        if isinstance(policy, DuplicatePolicy):
            return policy
        if isinstance(policy, str):
            try:
                return cls(policy.strip().lower())
            except ValueError:
                raise ValueError(
                    f"Invalid duplicate policy: {policy!r}. Valid values are: "
                    f"{', '.join(repr(member.value) for member in cls)}."
                ) from None
        raise TypeError(
            f"Invalid duplicate policy: {policy!r}. Please provide a DuplicatePolicy value, "
            f"for example DuplicatePolicy.FAIL."
        )
