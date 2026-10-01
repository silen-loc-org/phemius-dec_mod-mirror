"""Persistent, offline-only adapter from JSON-lines to the local Laya SDK."""

import json
import os
import sys

# Reserve stdout exclusively for the JSON-lines protocol. Native ML libraries may
# emit informational messages while importing or loading weights; route those to
# stderr so they can never corrupt a response line.
protocol_fd = os.dup(1)
os.dup2(2, 1)
protocol_stdout = os.fdopen(protocol_fd, "w", buffering=1)
sys.stdout = sys.stderr

import laya


MODEL_PATH = os.environ["LAYA_MODEL_PATH"]
agent = laya.load(MODEL_PATH)


def make_questions(request):
    decision = request.get("decision", "support_route")
    if decision == "classify":
        options = request.get("options", [])
        if not options:
            raise ValueError("options must contain at least one choice for classify")
        criteria = {option: option for option in options}
        return decision, {
            "choice": {
                "type": "choice",
                "instructions": "Which option best matches the input?",
                "criteria": criteria,
            }
        }

    if decision == "support_route":
        criteria = {
            "billing": "invoices, payments, duplicate charges, subscriptions, refunds",
            "technical": "bugs, outages, crashes, system errors, installation problems",
            "account": "passwords, profile, email address, sign-in, account access",
            "sales": "pricing, plans, upgrades, quotes, product demos, purchases",
            "general": "general questions and other requests",
        }
        return decision, {
            "route": {
                "type": "choice",
                "instructions": "Which support department should handle this request?",
                "criteria": criteria,
            }
        }
    if decision == "sentiment":
        return decision, {
            "sentiment": {
                "type": "choice",
                "instructions": "What is the overall sentiment of this text?",
                "criteria": {
                    "positive": "positive, satisfied, happy, appreciative",
                    "negative": "negative, dissatisfied, angry, frustrated",
                    "neutral": "neutral, factual, or no clear sentiment",
                },
            }
        }
    if decision == "urgency":
        return decision, {
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this request?",
                "criteria": ["low priority", "normal priority", "high priority", "critical, immediate attention required"],
            }
        }
    raise ValueError(f"unknown decision '{decision}'")


for line in sys.stdin:
    try:
        request = json.loads(line)
        decision, questions = make_questions(request)
        result = agent.predict(request["input"], questions)
        answers = result["answers"]
        answer = next(iter(answers.values()))

        if decision == "urgency":
            value = answer["score"]
            maximum = 3.0
            confidence = answer.get("answer_confidence", answer.get("confidence", 0.0))
            explanation = f"Laya ordinal urgency score from 0 (low) to {maximum:g} (critical)."
        else:
            value = answer.get("choice", answer.get("label"))
            confidence = answer.get("answer_confidence", answer.get("confidence", 0.0))
            explanation = "Decision produced by the local Laya model."

        response = {
            "decision": decision,
            "value": value,
            "confidence": float(confidence),
            "explanation": explanation,
            "local": True,
            "engine": "laya",
        }
    except Exception as error:  # Return an API error without killing the worker process.
        response = {"error": str(error)}

    protocol_stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
    protocol_stdout.flush()
