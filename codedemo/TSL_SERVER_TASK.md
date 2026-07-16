# TSL WebSocket Server Task

## Goal

Provide a lightweight Taiwan Sign Language recognition service over WebSocket so
clients can subscribe to real-time recognized text.

## Protocol

Endpoint:

```text
ws://127.0.0.1:8765/ws
```

Client messages:

```json
{"type":"subscribe","stream":"results"}
```

```json
{"type":"recognize","requestId":"req-1","payload":{...recognition request...}}
```

The recognition request payload uses the same schema as the existing
`/api/recognize` HTTP endpoint.

Server messages:

```json
{"type":"subscribed","stream":"results"}
```

```json
{"type":"result","requestId":"req-1","text":"HELLO","result":{...recognition response...}}
```

```json
{"type":"error","requestId":"req-1","error":"..."}
```

## Implementation

* Reuse the existing backend schema and inference service.
* Support multiple subscribers.
* Broadcast recognition results to subscribed clients.
* Keep the implementation dependency-free for this prototype.
* Provide a test client that subscribes, sends a sample recognition request, and
  verifies a result message is received.

## Run

Server:

```powershell
.\.venv311\Scripts\python.exe .\tools\tsl_websocket_server.py
```

Test client:

```powershell
.\.venv311\Scripts\python.exe .\tools\tsl_websocket_test_client.py
```

