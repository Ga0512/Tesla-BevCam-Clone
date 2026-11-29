const startButton = document.querySelector('#start');
const restartButton = document.querySelector('#restart');
const statusText = document.querySelector('#status');
const iframe = document.querySelector('#viewer');
let viewerReady = false;
let viewerUrl;
let generation = null;
let autoStartAfterReload = false;

iframe.addEventListener('load', () => {
  // O HTML do Rerun carrega antes do viewer WebAssembly terminar de iniciar.
  setTimeout(() => {
    viewerReady = true;
    void readStatus().catch(error => {
      statusText.textContent = `Conexão: ${error}`;
    });
    if (autoStartAfterReload) {
      autoStartAfterReload = false;
      void start();
    }
  }, 1500);
});

function showStatus(state, frame, error) {
  if (state === 'Aguardando') {
    statusText.textContent = viewerReady
      ? 'Pronto para transmitir os splats originais'
      : 'Carregando o viewer Rerun…';
    startButton.disabled = !viewerReady;
    startButton.textContent = 'Iniciar';
    restartButton.disabled = !viewerReady || !Number.isInteger(generation) || generation === 0;
  } else if (state === 'Enviando') {
    statusText.textContent = `Transmitindo quadro ${Math.max(0, frame + 1)} / 319`;
    startButton.disabled = true;
    startButton.textContent = 'Reproduzindo';
    restartButton.disabled = !viewerReady || !Number.isInteger(generation);
  } else if (state === 'Concluído') {
    statusText.textContent = 'Fim — último quadro mantido';
    startButton.disabled = true;
    startButton.textContent = 'Concluído';
    restartButton.disabled = !viewerReady || !Number.isInteger(generation);
  } else if (state === 'Reiniciando') {
    statusText.textContent = 'Voltando ao início…';
    startButton.disabled = true;
    restartButton.disabled = true;
  } else {
    statusText.textContent = error ? `Erro: ${error}` : `Estado: ${state}`;
    startButton.disabled = true;
    restartButton.disabled = !viewerReady || !Number.isInteger(generation);
  }
}

async function readStatus() {
  const response = await fetch('/status', { cache: 'no-store' });
  if (!response.ok) throw new Error(`Status HTTP ${response.status}`);
  const status = await response.json();
  if (generation !== null && status.generation !== generation) {
    generation = status.generation;
    viewerReady = false;
    autoStartAfterReload = true;
    startButton.disabled = true;
    restartButton.disabled = true;
    statusText.textContent = 'Reabrindo o Rerun no quadro zero…';
    const configResponse = await fetch('/config.json', { cache: 'no-store' });
    if (!configResponse.ok) throw new Error(`Configuração HTTP ${configResponse.status}`);
    viewerUrl = (await configResponse.json()).viewer_url;
    const url = new URL(viewerUrl);
    if (!['127.0.0.1', 'localhost'].includes(url.hostname) ||
        !['http:', 'https:'].includes(url.protocol)) {
      throw new Error('Endereço do viewer precisa ser local');
    }
    url.searchParams.set('replay', String(generation));
    iframe.src = url.href;
    return;
  }
  generation = status.generation;
  showStatus(status.state, status.frame, status.error);
}

async function start() {
  startButton.disabled = true;
  statusText.textContent = 'Iniciando a transmissão…';
  try {
    const response = await fetch('/start', { method: 'POST' });
    if (!response.ok) throw new Error(`Início HTTP ${response.status}`);
    await readStatus();
  } catch (error) {
    statusText.textContent = String(error);
    startButton.disabled = false;
  }
}
startButton.addEventListener('click', start);

async function restart() {
  restartButton.disabled = true;
  startButton.disabled = true;
  statusText.textContent = 'Voltando ao início…';
  try {
    const response = await fetch('/restart', { method: 'POST' });
    if (!response.ok) throw new Error(`Reinício HTTP ${response.status}`);
    await readStatus();
  } catch (error) {
    statusText.textContent = String(error);
    await readStatus().catch(() => {});
  }
}
restartButton.addEventListener('click', restart);

try {
  const queryUrl = new URLSearchParams(location.search).get('viewer');
  viewerUrl = queryUrl;
  if (!viewerUrl) {
    const configResponse = await fetch('/config.json', { cache: 'no-store' });
    if (!configResponse.ok) throw new Error(`Configuração HTTP ${configResponse.status}`);
    viewerUrl = (await configResponse.json()).viewer_url;
  }
  const parsed = new URL(viewerUrl);
  if (!['127.0.0.1', 'localhost'].includes(parsed.hostname) ||
      !['http:', 'https:'].includes(parsed.protocol)) {
    throw new Error('Endereço do viewer precisa ser local');
  }
  iframe.src = parsed.href;
  await readStatus();
  setInterval(() => {
    void readStatus().catch(error => {
      statusText.textContent = `Conexão: ${error}`;
    });
  }, 500);
} catch (error) {
  statusText.textContent = String(error);
  startButton.disabled = true;
}
