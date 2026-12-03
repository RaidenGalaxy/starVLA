"""One authenticated architecture contract; configured clocks are not signoff."""
import hashlib
from pathlib import Path
from .technology import properties

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/architecture.properties'


def read_architecture(path=CONFIG):
    values = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        key, value = line.split('=', 1)
        if key.strip() in values:
            raise ValueError('duplicate architecture key: ' + key)
        values[key.strip()] = value.strip()
    technology_path=None
    if 'technology_config'in values:
        technology_path=ROOT/values['technology_config']
        technology=properties(technology_path)
        if set(technology)&set(values):raise ValueError('architecture and technology keys overlap')
        values.update(technology)
    for key in ('schema_version', 'stages', 'rows', 'cols', 'core_period_ps',
                'memory_period_ps', 'dram_period_ps', 'sram_read_latency',
                'sram_macro_depth', 'sram_macro_width', 'sram_macro_count', 'sram_capacity_bytes'):
        values[key] = int(values[key])
    if values['stages'] != 2 or values['process'] not in ('asap7','tsmc7'):
        raise ValueError('only the two-stage architecture and declared process are supported')
    if (values['rows'],values['cols'])!=(8,8):raise ValueError('acceptance architecture must remain 8x8')
    if tuple(values[k] for k in ('core_period_ps', 'memory_period_ps', 'dram_period_ps')) != (1000, 2000, 1000):
        raise ValueError('acceptance clocks must be core=1GHz, memory=500MHz, DRAM=1ns')
    if values['sram_read_latency'] != 1 or tuple(values[k]for k in('sram_macro_depth','sram_macro_width','sram_macro_count','sram_capacity_bytes'))!=(1024,64,16,131072):
        raise ValueError('invalid SRAM organization')
    identity=Path(path).read_bytes()
    if technology_path is not None:identity+=b'\0'+technology_path.read_bytes()
    values['architecture_sha256'] = hashlib.sha256(identity).hexdigest()
    return values


ARCH = read_architecture()
CORE_PS = ARCH['core_period_ps']
MEMORY_PS = ARCH['memory_period_ps']
DRAM_PS = ARCH['dram_period_ps']

STREAMING_PE_PIPELINES = ('baseline', 'four_stage', 'four_stage_csa', 'four_stage_norm')


def pe_accept_to_commit(capabilities):
    return capabilities.get('pe_accept_to_commit_cycles',
        capabilities['stages']+capabilities.get('pe_state_read_latency',0)+capabilities.get('pe_commit_latency',0))


def validate_generated_contract(capabilities):
    for key in('architecture_sha256','process','sram_macro','core_period_ps','memory_period_ps','dram_period_ps'):
        if capabilities.get(key)!=ARCH[key]:raise ValueError('generated hardware contract differs: '+key)
    if capabilities.get('contexts')!=16 or capabilities.get('stages')!=2:
        raise ValueError('generated pipeline/context architecture differs')
    profile=capabilities.get('streaming_pe_pipeline','baseline')
    if profile not in STREAMING_PE_PIPELINES:
        raise ValueError('unknown streaming PE pipeline')
    if profile!='baseline' and (pe_accept_to_commit(capabilities),
            capabilities.get('pe_pipeline_intervals'),capabilities.get('feedback_issue_interval'))!=(3,4,4):
        raise ValueError('four-stage PE must commit three clocks after acceptance and reuse at four')


def require_f2(stages):
    if stages != ARCH['stages']:
        raise ValueError('only stages=2 is supported; historical HF builds cannot be reused')


def validate_dram(path):
    import configparser
    config = configparser.ConfigParser()
    config.read(path)
    if round(config.getfloat('timing', 'tCK') * 1000) != DRAM_PS:
        raise ValueError('DRAM tCK differs from architecture.properties')
