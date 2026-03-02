class ServiceRegistry(object):
    """Simple in-process service registry mirroring the cluster registry boundary."""

    def __init__(self):
        self._services = {}

    def register(self, name, service):
        self._services[name] = service

    def get(self, name):
        return self._services[name]

    def list_services(self):
        return dict(self._services)

