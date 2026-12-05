use axum::{
    body::Body,
    http::{header, StatusCode},
    response::Response,
};
use serde_json::{json, Value};

pub fn openai_error_value(
    message: &str,
    err_type: &str,
    code: Option<&str>,
    param: Option<&str>,
) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code,
        }
    })
}

pub fn openai_error_response(
    status: StatusCode,
    message: &str,
    err_type: &str,
    code: Option<&str>,
    param: Option<&str>,
) -> Response<Body> {
    let payload = openai_error_value(message, err_type, code, param);
    json_status_response(status, &payload)
}

pub fn anthropic_error_response(
    status: StatusCode,
    err_type: &str,
    message: &str,
    code: Option<&str>,
    param: Option<&str>,
) -> Response<Body> {
    let mut err_obj = json!({
        "type": err_type,
        "message": message,
    });
    if let Some(obj) = err_obj.as_object_mut() {
        if let Some(c) = code.filter(|s| !s.is_empty()) {
            obj.insert("code".to_string(), Value::String(c.to_string()));
        }
        if let Some(p) = param.filter(|s| !s.is_empty()) {
            obj.insert("param".to_string(), Value::String(p.to_string()));
        }
    }
    let payload = json!({
        "type": "error",
        "error": err_obj,
    });
    json_status_response(status, &payload)
}

pub fn json_status_response(status: StatusCode, payload: &Value) -> Response<Body> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}
