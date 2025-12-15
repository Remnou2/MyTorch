import logging

handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
)

logging.basicConfig(level=logging.DEBUG, handlers=[handler])
logger: logging.Logger = logging.getLogger()
