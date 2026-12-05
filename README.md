# binary-search-with-Ai-agent-with-multi-model-deploy----AWS
binary search with Ai-agent with multi model deploy ---AWS


from pathlib import Path
import textwrap
import zipfile

root = Path("/mnt/data/binary-search-bedrock-agent")
(root / "src").mkdir(parents=True, exist_ok=True)
(root / "events").mkdir(exist_ok=True)

project_files = {
    "src/app.py": r'''
import base64
import json
import logging
import os
import uuid
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger()
logger.setLevel(logging.INFO)

bedrock = boto3.client("bedrock-runtime")
s3 = boto3.client("s3")

MODEL_ID = os.environ.get(
    "BEDROCK_MODEL_ID",
    "anthropic.claude-haiku-4-5-20251001-v1:0"
)
OUTPUT_BUCKET = os.environ["OUTPUT_BUCKET"]
MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "4000"))


def api_response(status_code, payload):
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
            "Access-Control-Allow-Methods": "OPTIONS,POST",
        },
        "body": json.dumps(payload),
    }


def parse_request(event):
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")

    data = json.loads(body) if isinstance(body, str) else body
    prompt = str(data.get("prompt", "")).strip()
    language = str(data.get("language", "Python")).strip()[:40]

    if not prompt:
        raise ValueError("Include a non-empty 'prompt' in the JSON request.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Prompt must be {MAX_PROMPT_CHARS} characters or fewer."
        )
    return prompt, language


def generate_code(prompt, language):
    system_prompt = (
        "You are a careful senior software engineer and coding assistant. "
        "Generate correct, readable, runnable code for the user's task. "
        "State important assumptions briefly. For algorithms, include a small "
        "example and time and space complexity. Do not claim code was executed "
        "or tested unless it actually was. Return Markdown with fenced code."
    )
    user_message = (
        f"Requested language: {language}\n"
        f"Programming task: {prompt}\n\n"
        "For a binary-search task, implement iterative binary search over an "
        "ascending sorted list, return the matching index or -1, and explain "
        "that the input must be sorted."
    )

    result = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": system_prompt}],
        messages=[
            {"role": "user", "content": [{"text": user_message}]}
        ],
        inferenceConfig={
            "maxTokens": 1400,
            "temperature": 0.1,
            "topP": 0.9,
        },
    )

    return "".join(
        item.get("text", "")
        for item in result["output"]["message"]["content"]
        if "text" in item
    )


def lambda_handler(event, context):
    method = (
        event.get("requestContext", {})
        .get("http", {})
        .get("method", event.get("httpMethod", "POST"))
    )
    if method == "OPTIONS":
        return api_response(200, {"ok": True})

    try:
        prompt, language = parse_request(event)
        request_id = str(uuid.uuid4())
        logger.info(
            "Starting code generation request_id=%s language=%s",
            request_id,
            language,
        )

        answer = generate_code(prompt, language)
        if not answer.strip():
            raise RuntimeError("The model returned an empty response.")

        now = datetime.now(timezone.utc)
        record = {
            "request_id": request_id,
            "created_at": now.isoformat(),
            "prompt": prompt,
            "language": language,
            "model_id": MODEL_ID,
            "answer_markdown": answer,
        }
        object_key = (
            f"generated/{now:%Y/%m/%d}/{request_id}.json"
        )

        s3.put_object(
            Bucket=OUTPUT_BUCKET,
            Key=object_key,
            Body=json.dumps(record, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
            ServerSideEncryption="AES256",
        )

        return api_response(200, {
            "request_id": request_id,
            "model_id": MODEL_ID,
            "answer_markdown": answer,
            "saved_to": f"s3://{OUTPUT_BUCKET}/{object_key}",
        })

    except ValueError as exc:
        return api_response(400, {"error": str(exc)})
    except json.JSONDecodeError:
        return api_response(400, {"error": "Request body must be valid JSON."})
    except ClientError as exc:
        logger.exception("AWS service request failed")
        detail = exc.response.get("Error", {}).get(
            "Message", "Unknown AWS service error"
        )
        return api_response(502, {
            "error": "An AWS service request failed.",
            "detail": detail,
        })
    except Exception:
        logger.exception("Unhandled code-generation error")
        return api_response(500, {
            "error": "Code generation failed. Check Lambda CloudWatch logs."
        })
''',
    "template.yaml": r'''
AWSTemplateFormatVersion: '2010-09-09'
Transform: AWS::Serverless-2016-10-31
Description: Serverless AI coding agent using API Gateway, Lambda, Bedrock and S3.

Parameters:
  BedrockModelId:
    Type: String
    Default: anthropic.claude-haiku-4-5-20251001-v1:0
    Description: Bedrock model ID enabled in your AWS account and region.

Globals:
  Function:
    Runtime: python3.12
    Timeout: 60
    MemorySize: 512
    Architectures:
      - arm64
    Tracing: Active

Resources:
  GeneratedCodeBucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketEncryption:
        ServerSideEncryptionConfiguration:
          - ServerSideEncryptionByDefault:
              SSEAlgorithm: AES256
      PublicAccessBlockConfiguration:
        BlockPublicAcls: true
        BlockPublicPolicy: true
        IgnorePublicAcls: true
        RestrictPublicBuckets: true
      LifecycleConfiguration:
        Rules:
          - Id: ExpireGeneratedArtifacts
            Status: Enabled
            ExpirationInDays: 30

  CodeGeneratorFunction:
    Type: AWS::Serverless::Function
    Properties:
      CodeUri: src/
      Handler: app.lambda_handler
      Environment:
        Variables:
          OUTPUT_BUCKET: !Ref GeneratedCodeBucket
          BEDROCK_MODEL_ID: !Ref BedrockModelId
          MAX_PROMPT_CHARS: '4000'
      Policies:
        - S3WritePolicy:
            BucketName: !Ref GeneratedCodeBucket
        - Statement:
            - Effect: Allow
              Action:
                - bedrock:InvokeModel
                - bedrock:InvokeModelWithResponseStream
              Resource: '*'
      Events:
        GenerateApi:
          Type: HttpApi
          Properties:
            Path: /generate
            Method: POST
            PayloadFormatVersion: '2.0'

Outputs:
  ApiUrl:
    Description: HTTPS endpoint for the code-generation agent.
    Value: !Sub 'https://${ServerlessHttpApi}.execute-api.${AWS::Region}.amazonaws.com/generate'
  OutputBucket:
    Description: Private S3 bucket for generated response records.
    Value: !Ref GeneratedCodeBucket
''',
    "events/generate-binary-search.json": r'''
{
  "body": "{\"prompt\":\"Implement binary search, in Python. Include an iterative implementation, an example, and time and space complexity.\",\"language\":\"Python\"}"
}
''',
    "README.md": r'''
# Binary Search AI Coding Agent — AWS

A serverless coding agent based on the architecture in the supplied screenshot:

**Client → API Gateway (HTTP API) → AWS Lambda (Python 3.12) → Amazon Bedrock (Claude) → S3**, with logs in **Amazon CloudWatch**.

The endpoint accepts a programming task and returns a model-generated Markdown answer. Each response is also stored as a private JSON object in S3.

## Prerequisites

- AWS account with permission to create CloudFormation, Lambda, API Gateway, IAM, S3 and CloudWatch resources.
- AWS CLI configured with credentials.
- AWS SAM CLI installed.
- Access to the selected foundation model in Amazon Bedrock in your deployment region.

The default model ID is `anthropic.claude-haiku-4-5-20251001-v1:0`. If it is unavailable in your account or region, supply a model ID enabled for your Bedrock account.

## Deploy

Run these commands from the project directory:

```bash
sam build
sam deploy --guided
```

Suggested guided deployment values:
- Stack name: `binary-search-ai-agent`
- Region: a region where your selected Bedrock model is enabled (the reference diagram uses `us-west-2`, Oregon)
- Allow SAM to create IAM roles: `Y`
- Save settings to configuration: `Y`

To explicitly select the model:

```bash
sam deploy --guided --parameter-overrides BedrockModelId=anthropic.claude-haiku-4-5-20251001-v1:0
```

After deployment, copy the `ApiUrl` output. It will look like:

```text
https://<api-id>.execute-api.<region>.amazonaws.com/generate
```

That is your own HTTPS endpoint.

## Invoke your endpoint

Set the URL and send a request:

```bash
export API_URL="https://<api-id>.execute-api.<region>.amazonaws.com/generate"

curl -X POST "$API_URL" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Implement binary search, in Python",
    "language": "Python"
  }'
```

The response includes `answer_markdown`, `request_id`, `model_id` and the S3 location where the result was saved.

## Example request

```json
{
  "prompt": "Implement binary search, in Python. Include an example and complexity.",
  "language": "Python"
}
```

A suitable binary-search implementation for this request is:

```python
def binary_search(values, target):
    """Return target's index in ascending sorted values, or -1 if absent."""
    low, high = 0, len(values) - 1

    while low <= high:
        mid = (low + high) // 2

        if values[mid] == target:
            return mid
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid - 1

    return -1


numbers = [2, 5, 8, 12, 16, 23, 38, 56, 72, 91]
print(binary_search(numbers, 23))  # 5
print(binary_search(numbers, 10))  # -1
```

**Complexity:** O(log n) time and O(1) auxiliary space. The input list must be sorted in ascending order.

## Local Lambda smoke test

```bash
sam local invoke CodeGeneratorFunction \
  -e events/generate-binary-search.json
```

A local invocation still requires AWS credentials and network access to call Bedrock and S3.

## Monitoring and troubleshooting

- Open **AWS Lambda → Monitor → View CloudWatch logs** to inspect invocation logs and errors.
- Confirm the selected model is enabled in the deployment region.
- Verify the Lambda execution role has Bedrock invocation and S3 write permissions.
- HTTP `400`: invalid or missing request data.
- HTTP `502`: an AWS service request failed.
- HTTP `500`: an unexpected error; inspect the Lambda CloudWatch log stream.

## Security and production hardening

- The sample API is publicly reachable. Add Amazon Cognito or another authorizer, throttling and AWS WAF before production use.
- CORS is open (`*`) for simple testing. Restrict it to your frontend origin before production.
- Bedrock invocation is granted on `Resource: '*'` because model resource ARN formats vary. Narrow this to the selected model ARN where practical.
- Generated prompts and answers are stored in S3 for 30 days. Do not submit passwords, credentials, personal data or confidential source code.
- Model output is untrusted. Review and test generated code before using it. This demo does not execute generated code.
- Review Bedrock model availability and pricing before deployment.

## Clean up

Delete the CloudFormation stack when finished:

```bash
aws cloudformation delete-stack \
  --stack-name binary-search-ai-agent \
  --region <your-region>
```

If the S3 bucket contains generated records, empty it before deleting the stack.

## Architecture

```text
Client
  |
  | POST /generate
  v
Amazon API Gateway (HTTP API)
  |
  v
AWS Lambda — Python 3.12
  |                    \
  v                     v
Amazon Bedrock         Amazon S3
Claude model           Generated JSON records

Lambda logs and errors → Amazon CloudWatch
```
''',
    ".gitignore": r'''
.aws-sam/
__pycache__/
*.py[cod]
.env
.DS_Store
''',
}

for relative_path, content in project_files.items():
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")

zip_path = Path("/mnt/data/Binary-Search-AI-Agent-AWS.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            archive.write(path, path.relative_to(root.parent))

print(f"Created: {zip_path}")
print(f"Files packaged: {len(project_files)}")
print(f"ZIP size: {zip_path.stat().st_size:,} bytes")

<img width="1600" height="1000" alt="image" src="https://github.com/user-attachments/assets/c0fe28d2-9409-42b3-b9d4-4a3956e5f3de" />

<img width="1600" height="1000" alt="image" src="https://github.com/user-attachments/assets/1e09f77b-a88d-4faf-b347-765cb5efd21f" />






