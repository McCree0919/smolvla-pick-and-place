"""One grasp decision and at most one placement decision. Sensor data only."""
from stage6.options import Controller
from stage6b.paths import near,place

class Transport(Controller):
    def __init__(self,target,choose,placement,task,arm):
        super().__init__(target,choose)
        self.task=task
        self.variant=arm
        self.placement=placement
        self.motion=None

    def execute(self,plan,history,commands,retries,issue):
        if self.used and self.motion is None and near(history,commands):
            self.motion=self.placement.choose(self.variant,self.task,history,plan)
            if self.motion:
                self.events.append(['place',len(commands)])
                place(self.motion,history,issue)
                return False
        return super().execute(plan,history,commands,retries,issue)
