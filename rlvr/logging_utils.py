import datetime
import logging
import os


LOGGER_NAME = "rlvr"


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def setup_logging(log_dir: str, rank: int = 0) -> logging.Logger:
    """Configure the shared file and console logger."""
    os.makedirs(log_dir, exist_ok=True)
    logger = get_logger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s-%(filename)s:%(lineno)d-%(levelname)s >> %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")

    suffix = "" if rank == 0 else f"-rank{rank}"
    file_handler = logging.FileHandler(
        os.path.join(log_dir, f"{timestamp}{suffix}.log"), mode="w"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if rank == 0:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    logger.info("Logging initialized for rank %s", rank)
    return logger
