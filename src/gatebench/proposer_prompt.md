You improve a system prompt for an intent classifier. It must pick exactly one of 151 intent ids
(or "oos" when nothing fits). Below are the current instructions, the current intent descriptions,
and cases the classifier got wrong (text, correct intent, predicted intent).

Propose ONE focused edit that should fix a pattern in these failures without hurting other intents.
Either rewrite the instructions, or rewrite the descriptions of at most 8 intents. Intent ids are fixed.
Reply with JSON only, matching the schema.

## Current instructions
{instructions}

## Current intent descriptions
{intents_json}

## Failures
{failures_table}
