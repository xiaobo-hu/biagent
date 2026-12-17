import logging
import importlib
import time
import traceback
from typing import Any

from lerobot.robots.utils import load_function_from_string

logger = logging.getLogger(__name__)

def topic_init_pose(
    operator: Any,
    module_name: str,
    init_joint_positions: dict[str, float],
    init_config: Any = None,
) -> bool:
    """Initialize robot pose via the module's configured ROS2 service.

    Args:
        operator: ROS2 operator instance providing get_logger() and create_client().
        module_name: Module name to initialize.
        init_joint_positions: Target joint positions keyed by joint name.
        init_config: Init-function-specific configuration.
    Returns:
        True if the initialization request succeeded, False otherwise.
    """
    operator.send_command(module_name,init_joint_positions)
    return True

def service_init_pose(
    operator: Any,
    module_name: str,
    init_joint_positions: dict[str, float],
    init_config: Any = None,
) -> bool:
    """Initialize robot pose via the module's configured ROS2 service.

    Args:
        operator: ROS2 operator instance providing get_logger() and create_client().
        module_name: Module name to initialize.
        init_joint_positions: Target joint positions keyed by joint name.
        init_config: Init-function-specific configuration.

    Returns:
        True if the initialization request succeeded, False otherwise.
    """
    if not init_joint_positions:
        operator.get_logger().warning(
            f"No init_joint_positions provided for module '{module_name}', skipping initialization"
        )
        return True

    if not isinstance(init_config, dict):
        operator.get_logger().error(
            "The configured init_function 'service_init_pose' requires init_config to be a dictionary."
        )
        return False

    required_fields = {
        "service_name": init_config.get("service_name"),
        "service_type_module": init_config.get("service_type_module"),
        "service_type_name": init_config.get("service_type_name"),
        "service_request_builder": init_config.get("service_request_builder"),
    }
    missing_fields = [name for name, value in required_fields.items() if not value]
    if missing_fields:
        operator.get_logger().error(
            "service_init_pose is missing required config fields: "
            + ", ".join(missing_fields)
        )
        return False

    try:
        srv_module = importlib.import_module(init_config["service_type_module"])
        srv_type = getattr(srv_module, init_config["service_type_name"])
    except Exception as exc:
        operator.get_logger().error(
            f"Failed to load init service type "
            f"{init_config['service_type_module']}.{init_config['service_type_name']}: {exc}"
        )
        traceback.print_exc()
        return False

    request_builder = load_function_from_string(
        init_config["service_request_builder"],
        "service_request_builder",
    )
    response_ok = None
    if init_config.get("service_response_ok"):
        response_ok = load_function_from_string(
            init_config["service_response_ok"],
            "service_response_ok",
        )

    client = operator.create_client(srv_type, init_config["service_name"])

    service_availability_timeout = float(
        init_config.get("service_availability_timeout", 10.0)
    )
    service_response_timeout = float(
        init_config.get("service_response_timeout", 30.0)
    )

    if not client.wait_for_service(timeout_sec=service_availability_timeout):
        operator.get_logger().error(
            f"Init service '{init_config['service_name']}' unavailable "
            f"(waited {service_availability_timeout}s)"
        )
        try:
            operator.destroy_client(client)
        except Exception:
            pass
        return False

    operator.get_logger().info(
        f"Initializing module '{module_name}' via service with {len(init_joint_positions)} target joints"
    )
    try:
        request = request_builder(srv_type, {"joint_positions": init_joint_positions})
        future = client.call_async(request)
        start_time = time.time()
        while not future.done():
            if time.time() - start_time > service_response_timeout:
                operator.get_logger().error(
                    f"Init service '{init_config['service_name']}' timed out "
                    f"while waiting for response ({service_response_timeout}s)"
                )
                return False
            time.sleep(0.01)

        response = future.result()
        if response is None:
            operator.get_logger().error(
                f"Init service '{init_config['service_name']}' call returned None"
            )
            return False

        ok = response_ok(response) if response_ok is not None else True
        if ok:
            operator.get_logger().info(f"Init service '{init_config['service_name']}' call succeeded")
        return ok
    except Exception as exc:
        operator.get_logger().error(f"Init service '{init_config['service_name']}' call raised: {exc}")
        traceback.print_exc()
        return False
    finally:
        try:
            operator.destroy_client(client)
        except Exception:
            pass