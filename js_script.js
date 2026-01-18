<script>
      document.addEventListener('DOMContentLoaded', () => {
        const toggleButton = document.getElementById('chatbot-toggle-button');
        const popup = document.getElementById('chatbot-popup');
        const closeButton = document.getElementById('chatbot-close-button');
        const messagesContainer = document.getElementById('chatbot-messages');
        const inputField = document.getElementById('chatbot-input');
        const sendButton = document.getElementById('chatbot-send-button');
        const statusDisplay = document.getElementById('chatbot-status');

        const FLASK_API_URL = 'http://127.0.0.1:5000/api/get_response';

        toggleButton.addEventListener('click', () => {
          popup.style.display = popup.style.display === 'none' || popup.style.display === '' ? 'flex' : 'none';
        });

        closeButton.addEventListener('click', () => {
          popup.style.display = 'none';
        });

        sendButton.addEventListener('click', sendMessage);
        inputField.addEventListener('keypress', (e) => {
          if (e.key === 'Enter') {
            sendMessage();
          }
        });

        function addMessage(text, sender) {
          const messageDiv = document.createElement('div');
          messageDiv.classList.add(sender === 'user' ? 'user-message' : 'bot-message');
          messageDiv.textContent = text;
          messagesContainer.appendChild(messageDiv);
          messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }

        async function sendMessage() {
          const query = inputField.value.trim();
          if (!query) return;

          addMessage(query, 'user');
          inputField.value = '';
          setLoadingState(true, 'Bot is thinking...');

          try {
            const formData = new FormData();
            formData.append('query', query);

            const response = await fetch(FLASK_API_URL, {
              method: 'POST',
              body: formData,
            });

            if (!response.ok) {
              const errorData = await response.json().catch(() => ({ detail: 'Unknown error from server.' }));
              throw new Error(`Server error: ${response.status} - ${errorData.detail || errorData.error || 'Failed to get response'}`);
            }

            const data = await response.json();

            if (data.response) {
              addMessage(data.response, 'bot');
            } else if (data.error) {
              addMessage(`Error: ${data.error}`, 'bot');
              setLoadingState(false, 'Error occurred', true);
            } else {
              addMessage("Sorry, I didn't get a valid response.", 'bot');
              setLoadingState(false, 'Error: Invalid response', true);
            }
            setLoadingState(false, 'Ready');
          } catch (error) {
            console.error('Error sending message:', error);
            addMessage(`Client-side error: ${error.message}. Could not reach the bot.`, 'bot');
            setLoadingState(false, 'Error connecting', true);
          }
        }

        function setLoadingState(isLoading, message = 'Ready', isError = false) {
          sendButton.disabled = isLoading;
          inputField.disabled = isLoading;
          statusDisplay.textContent = message;
          statusDisplay.classList.remove('loading', 'error');
          if (isLoading) {
            statusDisplay.classList.add('loading');
          } else if (isError) {
            statusDisplay.classList.add('error');
          }
        }
      });
    </script>